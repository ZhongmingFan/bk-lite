"""自定义 SQL 采集页调试：在执行节点上用 SQL Exporter 单次执行当前这一条查询。

不保存模板，不下发到已接入实例。连接口令只在服务端读取，不回传页面。
"""

import json
import shlex
import uuid

import yaml

from apps.core.exceptions.base_app_exception import BaseAppException
from apps.core.utils.crypto.aes_crypto import AESCryptor
from apps.monitor.models import CollectConfig, MonitorPlugin
from apps.monitor.services.custom_sql_plugin import (
    SQL_COLLECTOR,
    SQL_TEMPLATE_TYPE,
    _sql_text,
    db_for_object,
)
from apps.node_mgmt.models.sidecar import Collector, CollectorConfiguration, Node
from apps.rpc.executor import Executor

_DEFAULT_PORTS = {"mysql": "3306", "mssql": "1433", "oracle": "1521", "postgres": "5432"}
_DEFAULT_TIMEOUT = "5s"
_FALLBACK_BIN = {
    ("linux", "x86_64"): "/opt/fusion-collectors/bin/sql_exporter",
    ("linux", "arm64"): "/opt/fusion-collectors/bin/sql_exporter",
    ("windows", "x86_64"): r"C:\fusion-collectors\bin\sql_exporter.exe",
}
_EXEC_TIMEOUT = 40
_DEBUG_ROW_LIMIT = 500
_MARKER = "BK_LITE_SQL_DEBUG_EOF"


def plugin_db_type(plugin: MonitorPlugin) -> str:
    monitor_object = plugin.monitor_object.all().order_by("id").first()
    if monitor_object is None:
        raise BaseAppException("自定义 SQL 模板必须绑定一个监控对象")
    db_type, _collect_type = db_for_object(monitor_object)
    return db_type


def _decode_secret(value) -> str:
    text = "" if value is None else str(value)
    if not text:
        return ""
    decoded = AESCryptor().try_decode(text)
    return text if decoded is None else str(decoded)


def _env_value(env: dict, name: str, config_id: str) -> str:
    if not isinstance(env, dict):
        return ""
    if name in env and env.get(name) not in (None, ""):
        return str(env.get(name))
    suffix = f"{name}__{str(config_id).upper()}"
    if suffix in env and env.get(suffix) not in (None, ""):
        return str(env.get(suffix))
    lowered = {str(key).upper(): value for key, value in env.items()}
    if name in lowered and lowered.get(name) not in (None, ""):
        return str(lowered.get(name))
    if suffix in lowered and lowered.get(suffix) not in (None, ""):
        return str(lowered.get(suffix))
    return ""


def _same_type_plugin_ids(db_type: str) -> list:
    ids = []
    plugins = MonitorPlugin.objects.filter(template_type=SQL_TEMPLATE_TYPE).prefetch_related("monitor_object")
    for plugin in plugins:
        monitor_object = plugin.monitor_object.all().order_by("id").first()
        if monitor_object is None:
            continue
        try:
            current, _collect_type = db_for_object(monitor_object)
        except BaseAppException:
            continue
        if current == db_type:
            ids.append(plugin.id)
    return ids


def _node_for_config(config: CollectConfig, deployed: CollectorConfiguration | None):
    if deployed is not None:
        node = deployed.nodes.all().order_by("id").first()
        if node is not None:
            return node
    instance = getattr(config, "monitor_instance", None)
    node_id = str(getattr(instance, "node_id", "") or "").strip()
    if node_id:
        return Node.objects.filter(id=node_id).first()
    return None


def list_debug_targets(plugin: MonitorPlugin) -> dict:
    db_type = plugin_db_type(plugin)
    plugin_ids = _same_type_plugin_ids(db_type)
    configs = list(
        CollectConfig.objects.filter(
            monitor_plugin_id__in=plugin_ids,
            is_child=False,
            collector=SQL_COLLECTOR,
        )
        .select_related("monitor_instance")
        .order_by("id")
    )
    deployed_rows = {
        row.id: row
        for row in CollectorConfiguration.objects.filter(id__in=[config.id for config in configs]).prefetch_related("nodes")
    }
    instances = []
    for config in configs:
        deployed = deployed_rows.get(config.id)
        env = deployed.env_config if deployed is not None else {}
        node = _node_for_config(config, deployed)
        instance = config.monitor_instance
        instances.append(
            {
                "id": config.id,
                "name": (getattr(instance, "name", "") or config.id),
                "host": _env_value(env, "SQL_EXPORTER_HOST", config.id),
                "port": _env_value(env, "SQL_EXPORTER_PORT", config.id),
                "database": _env_value(env, "SQL_EXPORTER_DB_NAME", config.id),
                "timeout": _env_value(env, "SCRAPE_TIMEOUT", config.id),
                "node_id": getattr(node, "id", "") or "",
                "node_name": getattr(node, "name", "") or "",
            }
        )
    nodes = [
        {"id": node.id, "name": node.name or node.id, "ip": node.ip or ""}
        for node in Node.objects.all().order_by("name", "id")
    ]
    return {"db_type": db_type, "instances": instances, "nodes": nodes}


def _instance_connection(plugin: MonitorPlugin, instance_id: str) -> dict:
    db_type = plugin_db_type(plugin)
    config = (
        CollectConfig.objects.filter(id=instance_id, is_child=False, collector=SQL_COLLECTOR)
        .select_related("monitor_instance")
        .first()
    )
    if config is None or config.monitor_plugin_id not in _same_type_plugin_ids(db_type):
        raise BaseAppException("没有找到这个已接入实例")
    deployed = CollectorConfiguration.objects.filter(id=config.id).prefetch_related("nodes").first()
    env = deployed.env_config if deployed is not None else {}
    node = _node_for_config(config, deployed)
    password = _decode_secret(_env_value(env, "SQL_EXPORTER_PASS", config.id))
    return {
        "host": _env_value(env, "SQL_EXPORTER_HOST", config.id),
        "port": _env_value(env, "SQL_EXPORTER_PORT", config.id) or _DEFAULT_PORTS.get(db_type, ""),
        "database": _env_value(env, "SQL_EXPORTER_DB_NAME", config.id),
        "username": _env_value(env, "SQL_EXPORTER_USER", config.id),
        "password": password,
        "node_id": getattr(node, "id", "") or "",
        "timeout": _env_value(env, "SCRAPE_TIMEOUT", config.id),
    }


def _columns(values) -> list:
    if values is None:
        return []
    if isinstance(values, str):
        values = [item.strip() for item in values.split(",")]
    if not isinstance(values, list):
        return []
    columns = []
    for item in values:
        text = str(item or "").strip()
        if text and text not in columns:
            columns.append(text)
    return columns


def _timeout_text(value) -> str:
    text = str(value or "").strip().lower()
    if text.endswith("s"):
        text = text[:-1].strip()
    if not text:
        return ""
    if not text.isdigit() or int(text) < 1:
        raise BaseAppException("查询超时必须是正整数秒")
    return f"{int(text)}s"


def _query_name(value) -> str:
    text = str(value or "").strip()
    if not text:
        return "debug"
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"q_{cleaned}"
    return cleaned[:63]


def render_debug_collector(db_type: str, query_name: str, sql: str, label_columns, value_columns) -> str:
    required_labels = _columns(label_columns)
    required_values = _columns(value_columns)
    document = {
        "db_type": db_type,
        "collector_name": "custom_sql",
        "queries": [{"query_name": query_name, "query": sql}],
    }
    if required_labels or required_values:
        metric = {
            "metric_name": "debug_probe",
            "type": "gauge",
            "help": "debug",
            "key_labels": required_labels,
            "values": required_values or ["debug_probe"],
            "query_ref": query_name,
        }
        if not required_values:
            metric["values"] = []
        document["metrics"] = [metric]
    else:
        document["metrics"] = []
    return yaml.safe_dump(document, allow_unicode=True, sort_keys=False)


def _binary_path(node: Node) -> str:
    operating_system = str(node.operating_system or "").strip().lower()
    architecture = str(node.cpu_architecture or "").strip().lower() or "x86_64"
    collector = (
        Collector.objects.filter(
            name=SQL_COLLECTOR,
            node_operating_system=operating_system,
            cpu_architecture=architecture,
        )
        .order_by("id")
        .first()
    )
    if collector is not None and (collector.executable_path or "").strip():
        return collector.executable_path.strip()
    fallback = _FALLBACK_BIN.get((operating_system, architecture))
    if not fallback:
        raise BaseAppException(f"这个节点没有可用的 SQL Exporter：{node.name or node.id}")
    return fallback


def _quote_powershell(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def build_debug_command(node: Node, collector_content: str, binary: str) -> tuple[str, str]:
    operating_system = str(node.operating_system or "").strip().lower()
    file_name = f"bklite_sql_debug_{uuid.uuid4().hex}.yml"
    if _MARKER in collector_content:
        raise BaseAppException("查询内容不能执行")
    if operating_system == "linux":
        path = f"/tmp/{file_name}"
        command = (
            "set +e\n"
            f"trap 'rm -f {shlex.quote(path)}' EXIT\n"
            f"cat > {shlex.quote(path)} <<'{_MARKER}'\n"
            f"{collector_content.rstrip()}\n"
            f"{_MARKER}\n"
            f"if [ ! -x {shlex.quote(binary)} ]; then\n"
            f"  printf '%s\\n' {shlex.quote(json.dumps({'success': False, 'error_type': 'config', 'error': f'SQL Exporter 不存在：{binary}', 'queries': []}, ensure_ascii=False))}\n"
            "  exit 0\n"
            "fi\n"
            f"{shlex.quote(binary)} --once --collector.file {shlex.quote(path)}\n"
        )
        return command, "sh"
    if operating_system == "windows":
        import base64

        encoded = base64.b64encode(collector_content.encode("utf-8")).decode("ascii")
        missing = json.dumps(
            {"success": False, "error_type": "config", "error": f"SQL Exporter 不存在：{binary}", "queries": []},
            ensure_ascii=False,
        )
        command = (
            "$ErrorActionPreference = 'Continue'\n"
            f"$configPath = Join-Path $env:TEMP {_quote_powershell(file_name)}\n"
            "try {\n"
            f"  [IO.File]::WriteAllBytes($configPath, [Convert]::FromBase64String('{encoded}'))\n"
            f"  if (-not (Test-Path -LiteralPath {_quote_powershell(binary)})) {{\n"
            f"    Write-Output {_quote_powershell(missing)}\n"
            "    exit 0\n"
            "  }\n"
            f"  & {_quote_powershell(binary)} --once --collector.file $configPath\n"
            "  exit $LASTEXITCODE\n"
            "} finally {\n"
            "  Remove-Item -LiteralPath $configPath -Force -ErrorAction SilentlyContinue\n"
            "}\n"
        )
        return command, "powershell"
    raise BaseAppException(f"不支持的节点操作系统：{operating_system or '未知'}")


def _extract_json(text: str):
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None


def _redact(text, secrets) -> str:
    result = "" if text is None else str(text)
    for secret in secrets:
        if secret:
            result = result.replace(str(secret), "***")
    return result


def _normalize_result(payload, stdout: str, stderr: str, secrets) -> dict:
    if not isinstance(payload, dict):
        message = _redact((stderr or stdout or "调试没有返回结果").strip(), secrets)
        lowered = message.lower()
        error_type = "timeout" if "timeout" in lowered or "timed out" in lowered else "sql"
        if "not found" in lowered or "不存在" in message or "no such file" in lowered:
            error_type = "config"
        return {
            "success": False,
            "error_type": error_type,
            "error": message,
            "duration_ms": None,
            "row_count": 0,
            "columns": [],
            "rows": [],
            "empty": False,
        }

    queries = payload.get("queries") if isinstance(payload.get("queries"), list) else []
    query = queries[0] if queries and isinstance(queries[0], dict) else {}
    success = bool(query.get("success")) if query else bool(payload.get("success"))
    error_type = str(query.get("error_type") or payload.get("error_type") or "")
    error = _redact(query.get("error") or payload.get("error") or "", secrets)
    columns = query.get("columns") if isinstance(query.get("columns"), list) else []
    rows = query.get("rows") if isinstance(query.get("rows"), list) else []
    row_count = query.get("row_count")
    if row_count is None:
        row_count = len(rows)
    try:
        row_count = int(row_count)
    except (TypeError, ValueError):
        row_count = len(rows)
    duration = query.get("duration_ms")
    if not success and not error_type:
        error_type = str(payload.get("error_type") or "sql")
    if not success and not error:
        error = _redact((stderr or stdout or "").strip(), secrets)
    preview_rows = rows[:_DEBUG_ROW_LIMIT]
    return {
        "success": success,
        "error_type": error_type,
        "error": error,
        "duration_ms": duration,
        "row_count": row_count,
        "columns": [str(column) for column in columns],
        "rows": preview_rows,
        "empty": bool(success and row_count == 0),
        "truncated": bool(query.get("truncated")) or len(rows) > len(preview_rows) or row_count > len(preview_rows),
    }


_CREDENTIAL_MESSAGES = {
    "forbidden": "当前组织不可使用所选凭据，请另选凭据或改用手动填写",
    "disabled": "所选凭据已停用，请另选凭据或改用手动填写",
    "not_found": "所选凭据不存在，请另选凭据或改用手动填写",
    "team_archived": "所选凭据所属组织已归档，请另选凭据或改用手动填写",
    "type_mismatch": "所选凭据不是用户名密码类型，请另选凭据",
    "incomplete": "所选凭据缺少用户名或密码，请检查凭据",
}


def _credential_account(credential_id, actor_context):
    from apps.monitor.services.vault_credential.apply import stored_actor
    from apps.monitor.services.vault_credential.errors import VaultCredentialError
    from apps.monitor.services.vault_credential.resolver import resolve_for_actor

    try:
        resolved = resolve_for_actor(stored_actor(actor_context or {}), credential_id, {"type_keys": ["sql"]})
    except VaultCredentialError as exc:
        raise BaseAppException(_CREDENTIAL_MESSAGES.get(exc.code, "读取所选凭据失败，请另选凭据或改用手动填写"))
    fields = resolved.fields or {}
    username = str(fields.get("username") or fields.get("user") or "").strip()
    password = fields.get("password")
    password = "" if password is None else str(password)
    if not username:
        raise BaseAppException(_CREDENTIAL_MESSAGES["incomplete"])
    return username, password


def run_debug(plugin: MonitorPlugin, payload, actor_context=None) -> dict:
    if plugin.template_type != SQL_TEMPLATE_TYPE:
        raise BaseAppException("当前模板不是自定义 SQL 模板")
    if not isinstance(payload, dict):
        raise BaseAppException("调试参数必须是对象")
    db_type = plugin_db_type(plugin)
    sql = _sql_text(payload.get("sql"))
    query_name = _query_name(payload.get("query_id"))
    mode = str(payload.get("mode") or "").strip() or "temp"
    node_id = str(payload.get("node_id") or "").strip()
    timeout = _timeout_text(payload.get("timeout"))

    if mode == "instance":
        connection = _instance_connection(plugin, str(payload.get("instance_id") or "").strip())
        if not node_id:
            node_id = connection["node_id"]
        if not timeout:
            timeout = _timeout_text(connection.get("timeout"))
    elif mode == "temp":
        connection = {
            "host": str(payload.get("host") or "").strip(),
            "port": str(payload.get("port") or "").strip() or _DEFAULT_PORTS.get(db_type, ""),
            "database": str(payload.get("database") or "").strip(),
            "username": str(payload.get("username") or "").strip(),
            "password": str(payload.get("password") or ""),
        }
        if not connection["host"]:
            raise BaseAppException("请填写数据库主机")
        credential_id = str(payload.get("credential_id") or "").strip()
        if credential_id:
            # 选了已有凭据：用户名和密码由服务端按凭据读取，不回传前端。
            connection["username"], connection["password"] = _credential_account(credential_id, actor_context)
        if not connection["username"]:
            raise BaseAppException("请填写用户名")
    else:
        raise BaseAppException("调试连接方式不正确")

    if not node_id:
        raise BaseAppException("请选择执行节点")
    node = Node.objects.filter(id=node_id).first()
    if node is None:
        raise BaseAppException("执行节点不存在")

    collector_content = render_debug_collector(
        db_type,
        query_name,
        sql,
        payload.get("label_columns"),
        payload.get("value_columns"),
    )
    binary = _binary_path(node)
    command, shell = build_debug_command(node, collector_content, binary)
    env = {
        "SQL_EXPORTER_DB_TYPE": db_type,
        "SQL_EXPORTER_HOST": connection["host"],
        "SQL_EXPORTER_PORT": str(connection["port"]),
        "SQL_EXPORTER_DB_NAME": connection["database"],
        "SQL_EXPORTER_USER": connection["username"],
        "SQL_EXPORTER_PASS": connection["password"],
    }
    timeout = timeout or _DEFAULT_TIMEOUT
    env["SCRAPE_TIMEOUT"] = timeout
    exec_timeout = max(_EXEC_TIMEOUT, int(timeout[:-1]) + 10)

    secrets = [connection.get("password") or ""]
    try:
        raw = Executor(node.id).execute_local(command, timeout=exec_timeout, shell=shell, env=env)
    except Exception as exc:
        message = _redact(str(exc), secrets)
        payload = _extract_json(message)
        if isinstance(payload, dict):
            # SQL Exporter 失败时以非 0 退出，节点把 stdout 放进异常文本。按 JSON 里的类型和原文返回。
            result = _normalize_result(payload, message, "", secrets)
            result["node_id"] = node.id
            result["called_once"] = "--once" in command
            return result
        lowered = message.lower()
        error_type = "timeout" if "timeout" in lowered or "timed out" in lowered else "connect"
        return {
            "success": False,
            "error_type": error_type,
            "error": message,
            "duration_ms": None,
            "row_count": 0,
            "columns": [],
            "rows": [],
            "empty": False,
            "node_id": node.id,
            "called_once": "--once" in command,
        }

    if isinstance(raw, dict):
        stdout = raw.get("stdout", raw.get("result", "")) or ""
        stderr = raw.get("stderr", raw.get("error", "")) or ""
    else:
        stdout = "" if raw is None else str(raw)
        stderr = ""
    stdout = _redact(stdout, secrets)
    stderr = _redact(stderr, secrets)
    result = _normalize_result(_extract_json(stdout), stdout, stderr, secrets)
    result["node_id"] = node.id
    result["called_once"] = "--once" in command
    return result
