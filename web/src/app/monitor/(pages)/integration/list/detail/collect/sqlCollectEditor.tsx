'use client';

import React, { useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { useScreenAwareRouter } from '@/console-layout';
import { createPortal } from 'react-dom';
import CredentialPicker from '@/components/credential-picker';
import ResizableTitle from '@/components/custom-table/resizableTitle';
import { Button, Cascader, Form, Input, Modal, Select, Spin, Table, Tooltip, message } from 'antd';
import { CheckCircleFilled, DashboardOutlined, PlusOutlined, QuestionCircleOutlined } from '@ant-design/icons';
import useIntegrationApi from '@/app/monitor/api/integration';
import { useCommon } from '@/app/monitor/context/common';
import { findCascaderPath } from '@/app/monitor/utils/common';
import { useTranslation } from '@/utils/i18n';
import { buildCollectNeedUpdateAssetUrl } from '@/app/monitor/utils/collectNeedUpdate';

export const SQL_EDIT_QUERY_STORAGE_PREFIX = 'custom-sql-edit-query:';

const SQL_DEBUG_CONNECTION_PREFIX = 'custom-sql-debug-connection:';
const SQL_DEBUG_MODAL_PREFIX = 'custom-sql-debug-modal-open:';
const MANUAL_CREDENTIAL_VALUE = '__credential_manual__';
const SQL_IDENT = /^[A-Za-z_][A-Za-z0-9_]{0,62}$/;
const DIMENSION_COLLAPSE_AFTER = 2;
const RESIZE_HANDLE_CLASS =
  '[&_th]:relative [&_.react-resizable-handle]:absolute [&_.react-resizable-handle]:right-0 [&_.react-resizable-handle]:top-0 [&_.react-resizable-handle]:z-[1] [&_.react-resizable-handle]:h-full [&_.react-resizable-handle]:w-2 [&_.react-resizable-handle]:cursor-col-resize';

const withResizableColumns = (
  columns: any[],
  widths: Record<string, number>,
  setWidths: React.Dispatch<React.SetStateAction<Record<string, number>>>
) =>
  columns.map((column) => {
    const key = String(column.key || column.dataIndex || '');
    const width = widths[key] || column.width || 160;
    return {
      ...column,
      width,
      onHeaderCell: () => ({
        width,
        resizeHandler: (nextWidth: number) => setWidths((current) => ({ ...current, [key]: nextWidth }))
      })
    };
  });

const DIMENSION_CHIP_CLASS =
  'inline-flex h-5 max-w-[7.5rem] min-w-0 items-center overflow-hidden rounded border border-[var(--color-border-1)] bg-[var(--color-fill-1)] px-1 font-mono text-[11px] leading-none text-[var(--color-text-2)]';

interface RememberedDebugConnection {
  host: string;
  port: string;
  database: string;
  username: string;
  timeout: string;
  nodeId: string;
  credentialId: string;
  mode: 'instance' | 'temp';
  instanceId?: string;
  saved?: boolean;
}

const readRememberedConnection = (pluginId: string): Partial<RememberedDebugConnection> => {
  try {
    const raw = localStorage.getItem(SQL_DEBUG_CONNECTION_PREFIX + pluginId);
    const parsed = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
};

const writeRememberedConnection = (pluginId: string, state: QueryDebugState) => {
  try {
    // 只记非密码字段和凭据选择，密码不写入浏览器存储。
    const data: RememberedDebugConnection = {
      host: state.host || '',
      port: state.port || '',
      database: state.database || '',
      username: state.username || '',
      timeout: state.timeout || '5',
      nodeId: state.nodeId || '',
      credentialId: state.credentialId || '',
      mode: state.mode,
      instanceId: state.instanceId || '',
      saved: true
    };
    localStorage.setItem(SQL_DEBUG_CONNECTION_PREFIX + pluginId, JSON.stringify(data));
  } catch {
    // 浏览器禁用存储时忽略。
  }
};

interface SqlCollectEditorProps {
  pluginId: string;
}

interface DebugInstance {
  id: string;
  name: string;
  host: string;
  port: string;
  database: string;
  timeout?: string;
  node_id: string;
  node_name: string;
}

interface DebugNode {
  id: string;
  name: string;
  ip?: string;
}

interface DebugResult {
  success: boolean;
  error_type?: string;
  error?: string;
  duration_ms?: number | null;
  row_count?: number;
  columns?: string[];
  rows?: any[][];
  empty?: boolean;
  truncated?: boolean;
}

interface QueryDebugState {
  panelOpen: boolean;
  mode: 'instance' | 'temp';
  instanceId?: string;
  nodeId?: string;
  host: string;
  port: string;
  database: string;
  timeout: string;
  username: string;
  password: string;
  credentialId?: string;
  running: boolean;
  result?: DebugResult | null;
  requestError?: string;
  sqlAtDebug?: string;
}

const DEFAULT_DEBUG_TIMEOUT = '5';

const timeoutReady = (value?: string) => /^[1-9]\d*$/.test(String(value || '').trim());

const DB_LABELS: Record<string, string> = {
  mysql: 'MySQL',
  mssql: 'SQL Server',
  oracle: 'Oracle',
  postgres: 'PostgreSQL'
};

const emptyMetric = () => ({
  metric_id: '',
  value_column: '',
  metric_type: 'gauge',
  display_name: '',
  help: '',
  unit: [] as Array<string | number>,
  label_columns: [] as string[]
});

const emptyQuery = () => ({
  query_id: '',
  sql: '',
  label_columns: [] as string[],
  metrics: [emptyMetric()]
});

const unitLeaf = (unit: unknown) => {
  if (Array.isArray(unit)) {
    const leaf = unit.at(-1);
    return leaf == null ? '' : String(leaf);
  }
  return String(unit || '').trim();
};

const splitColumns = (value: unknown) => {
  if (Array.isArray(value)) {
    return value.map((item) => String(item || '').trim()).filter(Boolean);
  }
  return String(value || '')
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
};

const isNumericValue = (value: unknown) => {
  if (value === null || value === undefined || value === '') return true;
  if (typeof value === 'number') return Number.isFinite(value);
  if (typeof value === 'boolean') return false;
  const text = String(value).trim();
  if (!text) return true;
  return /^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(text);
};


const splitTopLevel = (text: string, separator = ',') => {
  const parts: string[] = [];
  let depth = 0;
  let quote = '';
  let current = '';
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      current += ch;
      if (ch === quote) quote = '';
      continue;
    }
    if (ch === "'" || ch === '"' || ch === '\`') {
      quote = ch;
      current += ch;
      continue;
    }
    if (ch === '(') depth += 1;
    if (ch === ')') depth -= 1;
    if (ch === separator && depth === 0) {
      parts.push(current.trim());
      current = '';
      continue;
    }
    current += ch;
  }
  if (current.trim()) parts.push(current.trim());
  return parts;
};

const stripSqlNoise = (sql: string) =>
  String(sql || '')
    .replace(/--[^\n]*/g, ' ')
    .replace(/\/\*[\s\S]*?\*\//g, ' ');

const findKeyword = (text: string, keyword: RegExp, from = 0) => {
  let depth = 0;
  let quote = '';
  for (let i = from; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (ch === quote) quote = '';
      continue;
    }
    if (ch === "'" || ch === '"' || ch === '\`') {
      quote = ch;
      continue;
    }
    if (ch === '(') depth += 1;
    else if (ch === ')') depth -= 1;
    else if (depth === 0 && keyword.test(text.slice(i)) && (i === 0 || /\s|\)/.test(text[i - 1]))) {
      const match = text.slice(i).match(keyword);
      if (match) return { index: i, length: match[0].length };
    }
  }
  return null;
};

const normalizeExpr = (expr: string) =>
  String(expr || '')
    .replace(/[\`"\[\]]/g, '')
    .replace(/\s+/g, '')
    .toLowerCase();

const stripQualifier = (expr: string) => normalizeExpr(expr).replace(/^[a-z0-9_]+\.(?=[a-z0-9_]+$)/, '');

interface SelectItem {
  expr: string;
  alias: string;
}

const parseSelectItems = (sql: string): SelectItem[] => {
  const text = stripSqlNoise(sql);
  const select = findKeyword(text, /^select\b/i);
  if (!select) return [];
  let start = select.index + select.length;
  const distinct = text.slice(start).match(/^\s*(distinct|all)\b/i);
  if (distinct) start += distinct[0].length;
  const from = findKeyword(text, /^from\b/i, start);
  const list = text.slice(start, from ? from.index : undefined);
  return splitTopLevel(list).map((item) => {
    const asMatch = item.match(/^([\s\S]+?)\s+as\s+([^\s]+)$/i);
    if (asMatch) return { expr: asMatch[1].trim(), alias: asMatch[2].trim() };
    const implicit = item.match(/^([\s\S]*[)\w\`"'\]])\s+([A-Za-z_\`"\[][\w$\`"\[\]]*)$/);
    if (implicit && !/\b(end|distinct)\s*$/i.test(implicit[1])) {
      return { expr: implicit[1].trim(), alias: implicit[2].trim() };
    }
    const bare = item.trim();
    const tail = bare.match(/([^\s.]+)$/);
    return { expr: bare, alias: bare === '*' ? '' : tail ? tail[1] : bare };
  });
};

const parseGroupBy = (sql: string): string[] | null => {
  const text = stripSqlNoise(sql);
  const group = findKeyword(text, /^group\s+by\b/i);
  if (!group) return null;
  const start = group.index + group.length;
  let end = text.length;
  for (const keyword of [/^having\b/i, /^order\s+by\b/i, /^limit\b/i, /^offset\b/i, /^union\b/i, /^fetch\b/i, /^for\b/i]) {
    const found = findKeyword(text, keyword, start);
    if (found && found.index < end) end = found.index;
  }
  const items = splitTopLevel(text.slice(start, end));
  return items.length ? items : null;
};

const columnHasValues = (rows: any[][], columnIndex: number) =>
  (rows || []).some((row) => {
    const value = row?.[columnIndex];
    return value !== null && value !== undefined && value !== '';
  });

const columnIsNumeric = (rows: any[][], columnIndex: number) =>
  columnHasValues(rows, columnIndex) &&
  (rows || []).every((row) => {
    const value = row?.[columnIndex];
    return typeof value !== 'boolean' && isNumericValue(value);
  });

const columnIsKnownText = (rows: any[][], columnIndex: number) =>
  columnHasValues(rows, columnIndex) && !columnIsNumeric(rows, columnIndex);

const inferDimensionAndValueColumns = (sql: string, columns: string[], rows: any[][]) => {
  const groupItems = parseGroupBy(sql);
  if (groupItems) {
    const selectItems = parseSelectItems(sql);
    const dims: string[] = [];
    groupItems.forEach((item) => {
      const text = item.trim();
      let selectIndex = -1;
      if (/^\d+$/.test(text)) {
        selectIndex = Number(text) - 1;
      } else {
        selectIndex = selectItems.findIndex(
          (select) =>
            normalizeExpr(select.alias) === normalizeExpr(text) ||
            normalizeExpr(select.expr) === normalizeExpr(text) ||
            stripQualifier(select.expr) === stripQualifier(text) ||
            stripQualifier(select.alias) === stripQualifier(text)
        );
      }
      let column = '';
      if (selectIndex >= 0 && selectIndex < columns.length && selectItems.length === columns.length) {
        column = columns[selectIndex];
      } else {
        const direct = columns.find(
          (candidate) => normalizeExpr(candidate) === normalizeExpr(text) || stripQualifier(candidate) === stripQualifier(text)
        );
        column = direct || '';
      }
      if (column && !dims.includes(column)) dims.push(column);
    });
    if (dims.length) {
      const values = columns.filter((column, index) => !dims.includes(column) && !columnIsKnownText(rows, index));
      return { dimensions: dims, values, byGroupBy: true };
    }
  }
  return {
    dimensions: columns.filter((_, index) => !columnIsNumeric(rows, index)),
    values: columns.filter((_, index) => columnIsNumeric(rows, index)),
    byGroupBy: false
  };
};

const metricsFromDebugResult = (inferred: { dimensions: string[]; values: string[] }) => {
  if (!inferred.values.length) {
    return [{ ...emptyMetric(), label_columns: inferred.dimensions }];
  }
  return inferred.values.map((column) => ({
    ...emptyMetric(),
    value_column: column,
    metric_id: column,
    help: column,
    label_columns: inferred.dimensions.filter((dimension) => dimension !== column)
  }));
};

const metricsAreEmpty = (metrics: any) =>
  !Array.isArray(metrics) ||
  metrics.length === 0 ||
  metrics.every(
    (metric: any) =>
      !String(metric?.value_column || '').trim() &&
      !String(metric?.metric_id || '').trim() &&
      !String(metric?.display_name || '').trim() &&
      !String(metric?.help || '').trim() &&
      unitLeaf(metric?.unit) === ''
  );

const SectionTitle = ({ title, hint }: { title: string; hint?: string }) => (
  <div className="mb-3 flex flex-wrap items-center gap-2">
    <span className="text-[15px] font-semibold text-[var(--color-text-1)]">{title}</span>
    {hint ? <span className="text-[12px] text-[var(--color-text-3)]">{hint}</span> : null}
  </div>
);

const FieldLabel = ({ text, required }: { text: string; required?: boolean }) => (
  <div className="mb-1 text-[13px]">
    {required ? <span className="mr-1 text-[var(--color-fail)]">*</span> : null}
    {text}
  </div>
);

const SqlCollectEditor = ({ pluginId }: SqlCollectEditorProps) => {
  const { t, locale } = useTranslation();
  const router = useScreenAwareRouter();
  const searchParams = useSearchParams();
  const { getSqlCollectTemplate, updateSqlCollectTemplate, getSqlDebugTargets, debugSqlQuery } = useIntegrationApi();
  const commonContext = useCommon();
  const [form] = Form.useForm();
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [dbType, setDbType] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [listSlot, setListSlot] = useState<HTMLElement | null>(null);
  const [expandedDimensionKeys, setExpandedDimensionKeys] = useState<string[]>([]);

  useEffect(() => {
    const find = () => {
      const slot = document.getElementById('sql-query-list-slot');
      setListSlot((current) => (current === slot ? current : slot));
    };
    find();
    const observer = new MutationObserver(find);
    observer.observe(document.body, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, []);
  const [instances, setInstances] = useState<DebugInstance[]>([]);
  const [nodes, setNodes] = useState<DebugNode[]>([]);
  const [debugState, setDebugState] = useState<Record<string, QueryDebugState>>({});
  // 调试连接整页共用：所有查询共用同一份连接，密码只留在内存。
  const [debugConn, setDebugConn] = useState<QueryDebugState | null>(null);
  const [debugTargetsLoaded, setDebugTargetsLoaded] = useState(false);
  const [metricColumnWidths, setMetricColumnWidths] = useState<Record<string, number>>({
    value_column: 160,
    metric_id: 160,
    dimensions: 260,
    unit: 140,
    help: 180,
    action: 80
  });
  // 调试弹窗是否打开：按插件记在 localStorage，刷新或新增查询后保持。
  const [debugModalOpen, setDebugModalOpen] = useState(false);
  // 调试配置是否已确认保存；只有保存过的配置，「调试」才直接执行。
  const [debugConfigSaved, setDebugConfigSaved] = useState(false);
  // 打开调试配置前的连接，取消时还原，避免未确认的修改生效。
  const debugConnSnapshot = React.useRef<QueryDebugState | null>(null);

  useEffect(() => {
    let open = false;
    try {
      open = localStorage.getItem(SQL_DEBUG_MODAL_PREFIX + pluginId) === '1';
    } catch {
      open = false;
    }
    setDebugModalOpen(open);
    setDebugConfigSaved(readRememberedConnection(pluginId).saved === true);
  }, [pluginId]);

  const setDebugModal = (open: boolean) => {
    setDebugModalOpen(open);
    if (open) {
      debugConnSnapshot.current = debugConn;
    }
    try {
      localStorage.setItem(SQL_DEBUG_MODAL_PREFIX + pluginId, open ? '1' : '0');
    } catch {
      // 浏览器禁用存储时忽略。
    }
  };
  const watchedQueries = Form.useWatch('queries', form);

  const unitList = useMemo(
    () =>
      (commonContext?.groupedUnitList || []).map((item: any) => ({
        ...item,
        value: item.label
      })),
    [commonContext?.groupedUnitList]
  );

  const chinese = String(locale || '').toLowerCase().startsWith('zh');

  useEffect(() => {
    if (!pluginId) return;
    const load = async () => {
      setLoading(true);
      try {
        const data = await getSqlCollectTemplate(pluginId);
        setDbType(data?.db_type || '');
        const queries = toForm(data?.queries, unitList);
        form.setFieldsValue({ queries: queries.length ? queries : [emptyQuery()] });
        let target = 0;
        try {
          const storageKey = `${SQL_EDIT_QUERY_STORAGE_PREFIX}${pluginId}`;
          const wanted = sessionStorage.getItem(storageKey);
          if (wanted) {
            sessionStorage.removeItem(storageKey);
            const index = queries.findIndex((query: any) => query.query_id === wanted);
            if (index >= 0) target = index;
          }
        } catch {
          target = 0;
        }
        setSelectedIndex(target);
      } catch (error: any) {
        message.error(error?.message || t('common.operationFailed'));
      } finally {
        setLoading(false);
      }
    };
    load();
  }, [pluginId]);

  useEffect(() => {
    if (!pluginId) return;
    getSqlDebugTargets(pluginId)
      .then((data: any) => {
        setInstances(Array.isArray(data?.instances) ? data.instances : []);
        setNodes(Array.isArray(data?.nodes) ? data.nodes : []);
        if (data?.db_type) setDbType(data.db_type);
      })
      .catch(() => {
        setInstances([]);
        setNodes([]);
      })
      .finally(() => setDebugTargetsLoaded(true));
  }, [pluginId]);

  useEffect(() => {
    setDebugConn(null);
    setDebugTargetsLoaded(false);
  }, [pluginId]);

  useEffect(() => {
    if (!debugTargetsLoaded || debugConn) return;
    setDebugConn(blankDebug(instances.length > 0));
  }, [debugTargetsLoaded, debugConn, instances, nodes, dbType]);

  const toForm = (queries: any[] = [], units: any[] = unitList) =>
    queries.map((query) => ({
      query_id: query.query_id || '',
      sql: query.sql || '',
      label_columns: splitColumns(query.label_columns),
      metrics: (query.metrics || []).map((metric: any) => ({
        // 指标自己有维度字段就用它（包括明确保存的空维度）；旧数据没有该字段时落到查询级 label_columns
        label_columns:
          metric.label_columns !== undefined && metric.label_columns !== null
            ? splitColumns(metric.label_columns)
            : splitColumns(query.label_columns),
        metric_id: metric.metric_id || '',
        value_column: metric.value_column || '',
        metric_type: 'gauge',
        display_name: metric.display_name || '',
        help: metric.help || '',
        unit: (() => {
          const storedUnit = String(metric.unit || '').trim();
          if (!storedUnit || storedUnit === 'none') return [];
          return findCascaderPath(units, storedUnit);
        })()
      }))
    }));

  const toPayload = (queries: any[] = []) => ({
    queries: queries.map((query) => ({
      query_id: (query.query_id || '').trim(),
      sql: query.sql || '',
      metrics: (query.metrics || []).map((metric: any) => ({
        label_columns: splitColumns(metric.label_columns),
        metric_id: (metric.metric_id || '').trim(),
        value_column: (metric.value_column || '').trim(),
        metric_type: 'gauge',
        display_name: '',
        help: (metric.help || '').trim(),
        unit: unitLeaf(metric.unit).trim() || 'none'
      }))
    }))
  });

  const identRuleMessage = t('monitor.integrations.sqlQueryNameRule');

  const queryIdRules = [
    { required: true, message: t('common.required') },
    {
      validator: async (_: unknown, value: unknown) => {
        const text = String(value || '').trim();
        if (!text) return;
        if (!SQL_IDENT.test(text)) throw new Error(identRuleMessage);
        const queries = form.getFieldValue('queries') || [];
        const same = queries.filter((query: any) => String(query?.query_id || '').trim() === text);
        if (same.length > 1) throw new Error(t('monitor.integrations.sqlQueryNameDuplicate'));
      }
    }
  ];

  const metricIdentRules = (kind: 'metric_id' | 'value_column') => [
    { required: true, message: t('common.required') },
    {
      validator: async (_: unknown, value: unknown) => {
        const text = String(value || '').trim();
        if (!text) return;
        if (!SQL_IDENT.test(text)) throw new Error(identRuleMessage);
        if (kind !== 'metric_id') return;
        const queries = form.getFieldValue('queries') || [];
        const ids = queries.flatMap((query: any) =>
          (Array.isArray(query?.metrics) ? query.metrics : []).map((metric: any) => String(metric?.metric_id || '').trim())
        );
        if (ids.filter((id: string) => id === text).length > 1) {
          throw new Error(t('monitor.integrations.sqlMetricIdDuplicate'));
        }
      }
    }
  ];

  const handleSave = async () => {
    let values;
    try {
      values = await form.validateFields();
    } catch (error: any) {
      // 校验失败：字段上的原有提示保留，切到第一条出错的查询，让隐藏查询里的错误也能看到。
      const errorFields = Array.isArray(error?.errorFields) ? error.errorFields : [];
      const failed = errorFields.find((field: any) => field?.name?.[0] === 'queries' && typeof field.name[1] === 'number');
      if (failed) setSelectedIndex(failed.name[1]);
      return;
    }
    setSaving(true);
    try {
      const data = await updateSqlCollectTemplate(pluginId, toPayload(values.queries));
      setDbType(data?.db_type || dbType);
      form.setFieldsValue({ queries: toForm(data?.queries) });
      // 保存只更新模板。已有采集任务时提示可跳转到资产页，由用户自行选择重新下发，不自动同步。
      if (data?.has_collect_task) {
        Modal.confirm({
          title: t('monitor.integrations.sqlSaveHasTaskTitle'),
          content: t('monitor.integrations.sqlSaveHasTaskContent'),
          centered: true,
          okText: t('monitor.integrations.sqlSaveGoTasks'),
          cancelText: t('monitor.integrations.sqlSaveStay'),
          onOk: () =>
            router.push(
              buildCollectNeedUpdateAssetUrl({
                monitorObjectId: searchParams.get('id') || '',
                pluginId,
                needUpdate: false
              })
            )
        });
      } else {
        message.success(t('common.saveSuccess'));
      }
    } catch (error: any) {
      message.error(error?.message || t('common.operationFailed'));
    } finally {
      setSaving(false);
    }
  };

  const patchDebug = (key: string, patch: Partial<QueryDebugState>) => {
    setDebugState((current) => ({
      ...current,
      [key]: { ...(current[key] || blankDebug(instances.length > 0)), ...patch }
    }));
  };

  const patchConn = (patch: Partial<QueryDebugState>) => {
    setDebugConn((current) => ({ ...(current || blankDebug(instances.length > 0)), ...patch }));
  };

  const blankDebug = (hasInstances: boolean): QueryDebugState => {
    const remembered = readRememberedConnection(pluginId);
    const defaultPort = dbType === 'postgres' ? '5432' : dbType === 'mysql' ? '3306' : dbType === 'mssql' ? '1433' : dbType === 'oracle' ? '1521' : '';
    return {
    panelOpen: false,
    mode: hasInstances ? (remembered.mode === 'temp' ? 'temp' : 'instance') : 'temp',
    instanceId:
      remembered.instanceId && instances.some((item) => item.id === remembered.instanceId) ? remembered.instanceId : instances[0]?.id,
    nodeId: remembered.nodeId || (hasInstances ? instances[0]?.node_id : nodes[0]?.id),
    host: remembered.host || '',
    port: remembered.port || defaultPort,
    database: remembered.database || '',
    timeout: timeoutReady(remembered.timeout) ? String(remembered.timeout).trim() : DEFAULT_DEBUG_TIMEOUT,
    username: '',
    password: '',
    credentialId: remembered.credentialId || '',
    running: false,
    result: null
    };
  };

  const openDebugConfig = () => {
    setDebugModal(true);
  };

  const cancelDebugConfig = () => {
    if (debugConnSnapshot.current) setDebugConn(debugConnSnapshot.current);
    debugConnSnapshot.current = null;
    setDebugModal(false);
  };

  // 当前调试配置是否可用于执行调试（与 startDebug 的校验一致）。
  const debugConfigReady = () => {
    if (!debugConn) return false;
    const state = debugConn;
    const mode = instances.length === 0 ? 'temp' : state.mode;
    if (mode === 'instance') {
      if (!state.instanceId || !instances.find((item) => item.id === state.instanceId)) return false;
      return !!(state.nodeId || instances.find((item) => item.id === state.instanceId)?.node_id);
    }
    return !!(state.host.trim() && state.port.trim() && (state.credentialId || state.username.trim()) && state.nodeId);
  };

  // 「调试配置」确认：只校验并保存配置，不执行调试。
  const saveDebugConfig = () => {
    const state = debugConn || blankDebug(instances.length > 0);
    const mode = instances.length === 0 ? 'temp' : state.mode;
    if (mode === 'instance' && !state.instanceId) {
      message.error(t('monitor.integrations.sqlDebugInstanceLabel'));
      return;
    }
    if (mode === 'temp' && (!state.host.trim() || !state.port.trim() || (!state.credentialId && !state.username.trim()) || !state.nodeId)) {
      message.error(t('common.required'));
      return;
    }
    if (mode === 'instance' && !state.nodeId && !instances.find((item) => item.id === state.instanceId)?.node_id) {
      message.error(t('monitor.integrations.sqlDebugNode'));
      return;
    }
    writeRememberedConnection(pluginId, state);
    setDebugConfigSaved(true);
    debugConnSnapshot.current = null;
    setDebugModal(false);
  };

  // 「调试」：已保存且可用的配置直接执行；否则先打开调试配置。
  const runDebug = (key: string, queryIndex: number) => {
    if (!debugConfigSaved || !debugConfigReady()) {
      openDebugConfig();
      return;
    }
    if (!timeoutReady((debugConn || blankDebug(instances.length > 0)).timeout)) {
      message.error(t('monitor.integrations.sqlDebugTimeoutInvalid'));
      return;
    }
    startDebug(key, queryIndex);
  };

  const startDebug = async (key: string, queryIndex: number) => {
    const query = form.getFieldValue(['queries', queryIndex]) || {};
    const sql = String(query.sql || '').trim();
    if (!sql) {
      message.error(t('common.required'));
      return;
    }
    const state = debugConn || blankDebug(instances.length > 0);
    const mode = instances.length === 0 ? 'temp' : state.mode;
    if (mode === 'instance' && !state.instanceId) {
      message.error(t('monitor.integrations.sqlDebugInstanceLabel'));
      return;
    }
    if (mode === 'temp' && (!state.host.trim() || !state.port.trim() || (!state.credentialId && !state.username.trim()) || !state.nodeId)) {
      message.error(t('common.required'));
      return;
    }
    if (!timeoutReady(state.timeout)) {
      message.error(t('monitor.integrations.sqlDebugTimeoutInvalid'));
      return;
    }
    if (mode === 'instance' && !state.nodeId && !instances.find((item) => item.id === state.instanceId)?.node_id) {
      message.error(t('monitor.integrations.sqlDebugNode'));
      return;
    }
    patchDebug(key, { running: true, requestError: '' });
    try {
      const payload: Record<string, any> = {
        mode,
        query_id: query.query_id || 'debug',
        sql,
        // 调试只执行当前 SQL，不把已配置的维度列/指标列作为必须返回的列
        label_columns: [],
        value_columns: [],
        node_id: state.nodeId || '',
        timeout: state.timeout.trim()
      };
      if (mode === 'instance') {
        payload.instance_id = state.instanceId;
      } else {
        payload.host = state.host;
        payload.port = state.port;
        payload.database = state.database;
        payload.username = state.credentialId ? '' : state.username;
        payload.password = state.credentialId ? '' : state.password;
        if (state.credentialId) payload.credential_id = state.credentialId;
      }
      if (mode === 'temp') {
        writeRememberedConnection(pluginId, state);
      }
      const data = await debugSqlQuery(pluginId, payload);
      if (data?.success) {
        fillFromDebugResult(queryIndex, sql, data);
      }
      patchDebug(key, {
        running: false,
        result: data,
        sqlAtDebug: sql
      });
      setDebugModal(false);
    } catch (error: any) {
      patchDebug(key, {
        running: false,
        sqlAtDebug: sql,
        result: {
          success: false,
          error_type: 'sql',
          error: error?.message || t('common.operationFailed')
        }
      });
      setDebugModal(false);
    }
  };

  const fillFromDebugResult = (queryIndex: number, sql: string, result: DebugResult) => {
    const columns = (result.columns || []).map((column) => String(column));
    if (!columns.length) return;
    const inferred = inferDimensionAndValueColumns(sql, columns, result.rows || []);
    const nextMetrics = metricsFromDebugResult(inferred);
    form.setFieldValue(['queries', queryIndex, 'metrics'], nextMetrics);
    const metricCount = nextMetrics.length;
    const names: Array<Array<string | number>> = [['queries', queryIndex, 'query_id']];
    for (let metricIndex = 0; metricIndex < metricCount; metricIndex += 1) {
      names.push(['queries', queryIndex, 'metrics', metricIndex, 'value_column']);
      names.push(['queries', queryIndex, 'metrics', metricIndex, 'metric_id']);
    }
    form.validateFields(names).catch(() => undefined);
  };

  const stale = (key: string, sql: string) => {
    const state = debugState[key];
    if (!state?.result || state.sqlAtDebug == null) return false;
    return String(sql || '').trim() !== String(state.sqlAtDebug || '').trim();
  };
  const querySql = (queryIndex: number) =>
    String(watchedQueries?.[queryIndex]?.sql ?? form.getFieldValue(['queries', queryIndex, 'sql']) ?? '');

  const errorTitle = (errorType?: string) => {
    if (errorType === 'connect') return t('monitor.integrations.sqlDebugErrConnect');
    if (errorType === 'missing_columns') return t('monitor.integrations.sqlDebugErrMissing');
    if (errorType === 'timeout') return t('monitor.integrations.sqlDebugErrTimeout');
    if (errorType === 'sql') return t('monitor.integrations.sqlDebugErrSql');
    return '';
  };

  const removeQueryAt = (
    queryIndex: number,
    total: number,
    remove: (index: number | number[]) => void
  ) => {
    remove(queryIndex);
    const remaining = total - 1;
    setSelectedIndex((current) => {
      if (remaining <= 0) return 0;
      // 删除当前项：优先选后一条，删的是最后一条时选前一条。
      if (queryIndex === current) return Math.min(queryIndex, remaining - 1);
      // 删除当前项之前的一条：当前项前移一位。
      if (queryIndex < current) return current - 1;
      return current;
    });
  };

  const requestRemoveQuery = (
    queryIndex: number,
    total: number,
    remove: (index: number | number[]) => void
  ) => {
    const query = form.getFieldValue(['queries', queryIndex]) || {};
    // 空白查询：没有填写 SQL，也没有指标，直接删除。
    const blank = !String(query.sql || '').trim() && metricsAreEmpty(query.metrics);
    if (blank) {
      removeQueryAt(queryIndex, total, remove);
      return;
    }
    Modal.confirm({
      title: t('monitor.integrations.sqlDeleteQueryTitle', chinese ? '删除查询' : 'Delete query'),
      content: t(
        'monitor.integrations.sqlDeleteQueryConfirm',
        chinese ? '确定删除这条查询吗？删除后不能恢复。' : 'Delete this query? This cannot be undone.'
      ),
      centered: true,
      okText: t('common.delete'),
      cancelText: t('common.cancel'),
      okButtonProps: { danger: true },
      onOk: () => removeQueryAt(queryIndex, total, remove)
    });
  };

  const dbLabel = DB_LABELS[dbType] || dbType;
  const databaseFieldLabel =
    dbType === 'oracle' ? t('monitor.integrations.sqlDebugServiceName') : t('monitor.integrations.sqlDebugDatabase');

  return (
    <Spin spinning={loading}>
      <div className="px-[10px] h-[calc(100vh-270px)] overflow-y-auto">
        <div className="mb-4">
          <div className="mb-2 text-[24px] font-semibold text-[var(--color-text-1)]">
            {dbLabel || t('monitor.integrations.collect')}
          </div>
          <div className="text-[14px] text-[var(--color-text-2)]">
            {dbLabel
              ? (chinese
                ? `支持通过 SQL 查询，为 ${dbLabel} 采集自定义指标。请在查询内容里面编写查询，并指定结果中作为维度和数值的列。`
                : `Use SQL queries to collect custom metrics for ${dbLabel}. Write the queries in Query content, and specify which result columns are dimensions and which are values.`)
              : t('monitor.integrations.sqlTemplateHint')}
          </div>
        </div>
        <Form form={form} layout="vertical" initialValues={{ queries: [emptyQuery()] }}>
          <Form.List name="queries">
            {(queryFields, { add, remove }) => (
              <div className="flex flex-col gap-4">
                {listSlot ? createPortal(<div className="mb-2 mt-3 flex min-h-0 flex-1 flex-col rounded-md border border-[var(--color-border)] bg-[var(--color-bg-1)] p-2">
                  <div className="mb-2 flex shrink-0 items-center justify-between px-1">
                    <span className="text-[14px] font-semibold">{t('monitor.integrations.sqlQueryListTitle')}</span>
                    <span className="text-[12px] text-[var(--color-text-3)]">
                      {t('monitor.integrations.sqlQueryCount', '', { count: queryFields.length })}
                    </span>
                  </div>
                  <div className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto">
                    {queryFields.map((queryField, queryIndex) => {
                      const active = queryIndex === Math.min(selectedIndex, queryFields.length - 1);
                      const item = watchedQueries?.[queryIndex];
                      const name = String(item?.query_id || '').trim();
                      const metricCount = Array.isArray(item?.metrics)
                        ? item.metrics.filter((metric: any) => String(metric?.value_column || metric?.metric_id || '').trim()).length
                        : 0;
                      return (
                        <div
                          key={queryField.key}
                          role="button"
                          tabIndex={0}
                          className={`w-full cursor-pointer rounded-md px-2 py-1 text-left ${active ? 'bg-[#e6f4ff]' : 'hover:bg-[var(--color-fill-1,#fafafa)]'}`}
                          onClick={() => setSelectedIndex(queryIndex)}
                          onKeyDown={(event) => {
                            if (event.key === 'Enter' || event.key === ' ') setSelectedIndex(queryIndex);
                          }}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className={`truncate text-[13px] ${active ? 'font-medium text-[#1677ff]' : 'text-[var(--color-text-1)]'}`}>
                              {name || t('monitor.integrations.sqlUnnamedQuery')}
                            </div>
                            <button
                              type="button"
                              aria-label={t('monitor.integrations.sqlRemoveQuery')}
                              title={t('monitor.integrations.sqlRemoveQuery')}
                              className="flex h-[18px] w-[18px] flex-none items-center justify-center text-[18px] leading-[18px] text-[#f5483b] hover:opacity-70"
                              onClick={(event) => {
                                event.stopPropagation();
                                requestRemoveQuery(queryIndex, queryFields.length, remove);
                              }}
                            >
                              ×
                            </button>
                          </div>
                          <div className="flex items-center gap-1 text-[12px] text-[var(--color-text-3)]">
                            {active ? (
                              <Tooltip title={t('monitor.integrations.sqlCurrentQuery')}>
                                <CheckCircleFilled className="text-[12px] text-[#1677ff]" />
                              </Tooltip>
                            ) : null}
                            <span>{t('monitor.integrations.sqlMetricCount', '', { count: metricCount })}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  <button
                    type="button"
                    className="mt-2 w-full shrink-0 rounded-md border border-dashed border-[var(--color-border)] py-2 text-[#1677ff]"
                    onClick={() => {
                      add(emptyQuery());
                      setSelectedIndex(queryFields.length);
                    }}
                  >
                    + {t('monitor.integrations.sqlAddQuery')}
                  </button>
                </div>, listSlot) : null}
                <div className="flex min-w-0 flex-1 flex-col gap-4">
                {queryFields.map((queryField, queryIndex) => {
                  const key = String(queryField.key);
                  const state = debugState[key];
                  return (
                    <div
                      key={queryField.key}
                      className={`flex flex-col gap-4 ${queryIndex === Math.min(selectedIndex, queryFields.length - 1) ? '' : 'hidden'}`}
                    >
                      <div className="rounded-md border border-[var(--color-border)] p-3">
                      {/* 方案 B：查询内容在左，右侧一列只放「调试」和竖排控件，左右之间有竖分隔线。 */}
                      <div className="flex items-stretch gap-6">
                      <div className="flex min-w-0 flex-1 flex-col">
                        <SectionTitle title={t('monitor.integrations.sqlSectionQueryContent')} />
                      <div className="mb-3">
                        <Form.Item
                          className="mb-0"
                          label={
                            <span>
                              {t('monitor.integrations.sqlQueryId')}
                              <Tooltip title={t('monitor.integrations.sqlQueryNameRule')}>
                                <QuestionCircleOutlined className="ml-1 text-[var(--color-text-3)]" />
                              </Tooltip>
                            </span>
                          }
                          name={[queryField.name, 'query_id']}
                          validateTrigger={['onChange', 'onBlur']}
                          rules={queryIdRules}
                        >
                          <Input className="w-[260px]" placeholder="pending_orders" />
                        </Form.Item>
                      </div>
                      <div className="mb-1 text-[14px]">{t('monitor.integrations.sqlQuery')}</div>
                      <div className="flex min-h-0 flex-1 flex-col">
                      <Form.Item
                        className="mb-0 min-w-0 w-full"
                        style={{ marginBottom: 0 }}
                        name={[queryField.name, 'sql']}
                        rules={[{ required: true, message: t('common.required') }]}
                      >
                        <Input.TextArea
                          rows={8}
                          wrap="off"
                          className="font-mono"
                          style={{ fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace', minHeight: 200, whiteSpace: 'pre', overflowX: 'auto' }}
                          placeholder="SELECT region, status, pending_count, amount FROM orders"
                        />
                      </Form.Item>
                      </div>

                      </div>
                      <div className="w-px flex-none self-stretch bg-[#eef0f4]" />
                      {/* 「调试」分区：右侧一列从上到下为执行节点、查询超时、「数据库配置」和「调试」同一行；调试结果在下方通栏。 */}
                      {(() => {
                        const conn = debugConn || blankDebug(instances.length > 0);
                        const instanceMode = instances.length > 0 && conn.mode === 'instance';
                        return (
                          <div className="w-[300px] flex-none">
                          <SectionTitle title={t('monitor.integrations.sqlSectionDebug')} />
                          <div className="flex flex-col items-start gap-3">
                            <div className="flex w-full min-w-0 flex-col gap-1">
                              <div className="flex flex-col items-start gap-1.5">
                                <Tooltip title={t('monitor.integrations.sqlDebugNodeTip')}>
                                  <span className="inline-flex items-center whitespace-nowrap text-[14px] text-[var(--color-text-1)]">
                                    {t('monitor.integrations.sqlDebugNode')}
                                    <QuestionCircleOutlined className="ml-1 text-[var(--color-text-3)]" />
                                  </span>
                                </Tooltip>
                                <Select
                                  className="w-full max-w-full"
                                  style={{ width: '100%', maxWidth: '100%' }}
                                  aria-label={t('monitor.integrations.sqlDebugNode')}
                                  value={conn.nodeId}
                                  options={nodes.map((node) => {
                                    const label = node.ip ? `${node.name} (${node.ip})` : node.name;
                                    return { value: node.id, label, title: label };
                                  })}
                                  optionRender={(option) => (
                                    <Tooltip title={option.data.title}>
                                      <span className="block min-w-0 truncate">{option.label}</span>
                                    </Tooltip>
                                  )}
                                  onChange={(value) => patchConn({ nodeId: value })}
                                />
                              </div>
                              {instanceMode ? (
                                <div className="text-[12px] text-[var(--color-text-3)]">{t('monitor.integrations.sqlDebugNodeHint')}</div>
                              ) : null}
                            </div>
                            <div className="flex flex-none flex-col items-start gap-1.5">
                              <span className="whitespace-nowrap text-[14px] text-[var(--color-text-1)]">{t('monitor.integrations.sqlDebugTimeout')}</span>
                              <Input
                                className="w-[128px]"
                                style={{ width: 128 }}
                                value={conn.timeout}
                                addonAfter="s"
                                aria-label={t('monitor.integrations.sqlDebugTimeout')}
                                onChange={(event) => {
                                  const timeout = event.target.value;
                                  const next = { ...conn, timeout };
                                  setDebugConn(next);
                                  if (debugConfigSaved) writeRememberedConnection(pluginId, next);
                                }}
                              />
                            </div>
                            <div className="mt-1 flex flex-none items-center gap-2">
                              <Button className="flex-none" onClick={openDebugConfig}>
                                {t('monitor.integrations.sqlDebugConfigTitle')}
                              </Button>
                              <Button type="primary" className="flex-none" loading={!!state?.running} onClick={() => runDebug(key, queryIndex)}>
                                {state?.running ? t('monitor.integrations.trialRunSpinning') : t('monitor.integrations.trialRun')}
                              </Button>
                            </div>
                          </div>
                          </div>
                        );
                      })()}
                      </div>
                      {state?.result ? (
                      <>
                      <div className="mt-4 border-t border-[#eef0f4] pt-[14px]">
                      <div className="flex items-center gap-2">
                        <DashboardOutlined className="text-[var(--color-primary)] text-[15px]" />
                        <div className="text-[14px] font-medium">{t('monitor.integrations.sqlDebugResult')}</div>
                      </div>
                      </div>
                      <DebugResultBlock
                          result={state.result}
                          stale={stale(key, querySql(queryIndex))}
                          t={t}
                          errorTitle={errorTitle}
                        />
                      </>
                      ) : null}

                      </div>

                      <div className="rounded-md border border-[var(--color-border)] p-3">
                        <SectionTitle title={t('monitor.integrations.sqlSectionMetrics')} />

                      <Form.List name={[queryField.name, 'metrics']}>
                        {(metricFields, metricOps) => {
                          // 维度下拉选项：只取当前查询调试成功且未过期的结果列名。
                          const dimensionColumns = (() => {
                            const result = state?.result;
                            if (!result?.success || stale(key, querySql(queryIndex))) return [] as string[];
                            return (result.columns || []).map((column) => String(column));
                          })();
                          // 每个指标单独设置自己的维度，编辑只作用于当前这一行指标。
                          const dimensionEditor = (dimensionPath: Array<string | number>, dimensionValues: unknown[]) => {
                          const selectedDimensions = dimensionValues.map((item: unknown) => String(item ?? '').trim());
                          const dimensionKey = dimensionPath.join('.');
                          const expanded = expandedDimensionKeys.includes(dimensionKey);
                          const collapsed = dimensionValues.length > DIMENSION_COLLAPSE_AFTER && !expanded;
                          const dimensionOptions = (dimValue: unknown, dimensionIndex: number) => {
                            const currentValue = String(dimValue ?? '').trim();
                            const taken = new Set(
                              selectedDimensions.filter((item: string, index: number) => index !== dimensionIndex && item)
                            );
                            const values = dimensionColumns.filter((column) => !taken.has(column) || column === currentValue);
                            if (currentValue && !values.includes(currentValue)) values.unshift(currentValue);
                            return values.map((column) => ({ value: column, label: column }));
                          };
                          const expandDimensions = () => {
                            setExpandedDimensionKeys((current) => (current.includes(dimensionKey) ? current : [...current, dimensionKey]));
                          };
                          const collapseDimensions = () => {
                            setExpandedDimensionKeys((current) => current.filter((item) => item !== dimensionKey));
                          };
                          if (collapsed) {
                            const names = selectedDimensions.filter(Boolean);
                            const visibleNames = names.slice(0, DIMENSION_COLLAPSE_AFTER);
                            const hiddenCount = Math.max(names.length - visibleNames.length, 0);
                            return (
                              <button
                                type="button"
                                aria-expanded={false}
                                aria-label={t('monitor.integrations.sqlDimensionExpand')}
                                title={names.join(', ')}
                                className="flex max-w-full min-w-0 flex-nowrap items-center gap-1 overflow-hidden rounded-md px-0 py-1 text-left hover:opacity-80"
                                onClick={expandDimensions}
                              >
                                {visibleNames.map((name) => (
                                  <span key={name} className={DIMENSION_CHIP_CLASS}>
                                    <span className="min-w-0 truncate">{name}</span>
                                  </span>
                                ))}
                                {hiddenCount ? (
                                  <span className="flex-none text-[12px] text-[var(--color-text-3)]">+{hiddenCount}</span>
                                ) : null}
                              </button>
                            );
                          }
                          return (
                            <div className="flex flex-wrap items-center gap-2">
                              {dimensionValues.map((dimValue: unknown, dimensionIndex: number) => (
                                <div
                                  key={dimensionIndex}
                                  className="inline-flex h-[34px] items-center gap-1 rounded-md border border-[var(--color-border)] bg-[var(--color-bg-1)] pl-1 pr-1"
                                >
                                  <Select
                                    variant="borderless"
                                    className="min-w-[120px]"
                                    popupMatchSelectWidth={false}
                                    value={String(dimValue ?? '') || undefined}
                                    placeholder={chinese ? '选择维度列' : 'Select dimension column'}
                                    options={dimensionOptions(dimValue, dimensionIndex)}
                                    notFoundContent={chinese ? '暂无可选列，请先调试查询' : 'No columns yet. Run debug first.'}
                                    onChange={(value) => {
                                      const current = Array.isArray(form.getFieldValue(dimensionPath)) ? [...form.getFieldValue(dimensionPath)] : [];
                                      current[dimensionIndex] = value ?? '';
                                      form.setFieldValue(dimensionPath, current);
                                    }}
                                  />
                                  <button
                                    type="button"
                                    aria-label={t('common.delete')}
                                    className="flex h-4 w-4 flex-none items-center justify-center text-[16px] leading-4 text-[#f5483b] hover:opacity-70"
                                    onClick={() => {
                                      const current = Array.isArray(form.getFieldValue(dimensionPath)) ? [...form.getFieldValue(dimensionPath)] : [];
                                      current.splice(dimensionIndex, 1);
                                      form.setFieldValue(dimensionPath, current);
                                    }}
                                  >
                                    ×
                                  </button>
                                </div>
                              ))}
                              <Button
                                type="link"
                                className="px-0"
                                icon={<PlusOutlined />}
                                aria-label={t('monitor.integrations.sqlAddDimension')}
                                title={t('monitor.integrations.sqlAddDimension')}
                                onClick={() => {
                                  const current = Array.isArray(form.getFieldValue(dimensionPath)) ? [...form.getFieldValue(dimensionPath)] : [];
                                  expandDimensions();
                                  form.setFieldValue(dimensionPath, [...current, '']);
                                }}
                              />
                              {dimensionValues.length > DIMENSION_COLLAPSE_AFTER ? (
                                <Button type="link" className="px-0" onClick={collapseDimensions}>
                                  {t('monitor.integrations.sqlDimensionCollapse')}
                                </Button>
                              ) : null}
                            </div>
                          );
                          };
                          const rows = metricFields.length
                            ? metricFields.map((field, index) => ({ ...field, metricIndex: index, dimensionOnly: false }))
                            : [{ key: 'dimension-only', name: -1, metricIndex: 0, dimensionOnly: true }];
                          return (
                            <div className="max-w-full overflow-hidden">
                            <Table
                              size="small"
                              pagination={false}
                              rowKey="key"
                              dataSource={rows}
                              tableLayout="fixed"
                              scroll={{ x: 'max-content' }}
                              components={{ header: { cell: ResizableTitle } }}
                              className={`[&_.ant-table-cell]:align-top [&_.ant-table-tbody>tr:last-child>td]:border-b-0 ${RESIZE_HANDLE_CLASS}`}
                              columns={withResizableColumns([
                                {
                                  title: t('common.id'),
                                  key: 'value_column',
                                  width: 160,
                                  render: (_: unknown, record: any) => {
                                    if (record.dimensionOnly) return null;
                                    const valueColumn = form.getFieldValue(['queries', queryField.name, 'metrics', record.name, 'value_column']);
                                    const result = state?.result;
                                    const sqlNow = querySql(queryIndex);
                                    const canJudge = !!result?.success && !stale(key, sqlNow) && Array.isArray(result.rows);
                                    const columnIndex = (result?.columns || []).indexOf(valueColumn);
                                    const nonNumeric =
                                      canJudge &&
                                      !!valueColumn &&
                                      columnIndex >= 0 &&
                                      (result?.rows || []).some((row) => !isNumericValue(row?.[columnIndex]));
                                    return (
                                      <div>
                                        <Form.Item
                                          className="mb-0"
                                          name={[record.name, 'value_column']}
                                          validateTrigger={['onChange', 'onBlur']}
                                          rules={metricIdentRules('value_column')}
                                        >
                                          <Input variant="borderless" className="px-0" />
                                        </Form.Item>
                                        {nonNumeric ? (
                                          <div className="pt-1 text-[12px] text-[#ff4d4f]">
                                            {t('monitor.integrations.sqlDebugNonNumeric')}
                                          </div>
                                        ) : null}
                                      </div>
                                    );
                                  }
                                },
                                {
                                  title: t('common.name'),
                                  key: 'metric_id',
                                  width: 160,
                                  render: (_: unknown, record: any) =>
                                    record.dimensionOnly ? null : (
                                      <Form.Item
                                        className="mb-0"
                                        name={[record.name, 'metric_id']}
                                        validateTrigger={['onChange', 'onBlur']}
                                        rules={metricIdentRules('metric_id')}
                                      >
                                        <Input variant="borderless" className="px-0" />
                                      </Form.Item>
                                    )
                                },
                                {
                                  title: (
                                    <Tooltip title={t('monitor.integrations.sqlDimensionHint')}>
                                      <span>{t('monitor.integrations.dimension')}</span>
                                    </Tooltip>
                                  ),
                                  key: 'dimensions',
                                  width: 260,
                                  render: (_: unknown, record: any) => {
                                    if (record.dimensionOnly) {
                                      const queryDims = watchedQueries?.[queryField.name]?.label_columns;
                                      return dimensionEditor(
                                        ['queries', queryField.name, 'label_columns'],
                                        Array.isArray(queryDims) ? queryDims : []
                                      );
                                    }
                                    const metricDims = watchedQueries?.[queryField.name]?.metrics?.[record.name]?.label_columns;
                                    return dimensionEditor(
                                      ['queries', queryField.name, 'metrics', record.name, 'label_columns'],
                                      Array.isArray(metricDims) ? metricDims : []
                                    );
                                  }
                                },
                                {
                                  title: t('monitor.integrations.sqlUnit'),
                                  key: 'unit',
                                  width: 140,
                                  render: (_: unknown, record: any) =>
                                    record.dimensionOnly ? null : (
                                      <Form.Item className="mb-0" name={[record.name, 'unit']}>
                                        <Cascader showSearch allowClear options={unitList} placeholder={chinese ? '无' : 'None'} />
                                      </Form.Item>
                                    )
                                },
                                {
                                  title: t('common.descripition'),
                                  key: 'help',
                                  width: 180,
                                  render: (_: unknown, record: any) =>
                                    record.dimensionOnly ? null : (
                                      <Form.Item className="mb-0" name={[record.name, 'help']}>
                                        <Input variant="borderless" className="px-0" />
                                      </Form.Item>
                                    )
                                },
                                {
                                  title: t('common.action'),
                                  key: 'action',
                                  width: 80,
                                  render: (_: unknown, record: any) =>
                                    record.dimensionOnly ? null : (
                                      <Button type="link" className="px-0" onClick={() => metricOps.remove(record.name)}>
                                        {t('common.delete')}
                                      </Button>
                                    )
                                }
                              ], metricColumnWidths, setMetricColumnWidths)}
                            />
                            <div className="py-1">
                              <Button
                                type="link"
                                className="px-0"
                                icon={<PlusOutlined />}
                                onClick={() => {
                                  const metricsPath = ['queries', queryField.name, 'metrics'];
                                  const currentMetrics = form.getFieldValue(metricsPath) || [];
                                  const carried = currentMetrics.length
                                    ? []
                                    : splitColumns(form.getFieldValue(['queries', queryField.name, 'label_columns']));
                                  form.setFieldValue(metricsPath, [...currentMetrics, { ...emptyMetric(), label_columns: carried }]);
                                }}
                              >
                                {t('monitor.integrations.sqlAddMetric')}
                              </Button>
                            </div>
                            </div>
                          );
                        }}
                      </Form.List>
                      </div>
                    </div>
                  );
                })}
                {(() => {
                  const currentIndex = Math.min(selectedIndex, queryFields.length - 1);
                  const currentField = queryFields[currentIndex];
                  if (!currentField) return null;
                  const conn = debugConn || blankDebug(instances.length > 0);
                  return (
                    <Modal
                      open={debugModalOpen}
                      width={720}
                      centered
                      styles={{ body: { overflowX: 'hidden', maxWidth: '100%', maxHeight: 'calc(100vh - 240px)', overflowY: 'auto' } }}
                      footer={
                        <div className="flex justify-end gap-2">
                          <Button onClick={cancelDebugConfig}>
                            {t('monitor.integrations.sqlDebugCancel')}
                          </Button>
                          <Button type="primary" onClick={saveDebugConfig}>
                            {t('common.confirm')}
                          </Button>
                        </div>
                      }
                      maskClosable={false}
                      onCancel={cancelDebugConfig}
                      title={<span>{t('monitor.integrations.sqlDebugConfigTitle')}</span>}
                    >
                          <div>
                            <div className="mb-4 rounded-md border border-[var(--color-border)] bg-[var(--color-fill-1,#fafafa)] px-3 py-2 text-[12px] text-[var(--color-text-3)]">
                              {t('monitor.integrations.sqlDebugConfigHint')}
                            </div>
                            {instances.length > 0 ? (
                              <div className="mb-4">
                              <div className="mb-2 text-[13px] font-medium text-[var(--color-text-1)]">{t('monitor.integrations.sqlDebugConfigSource')}</div>
                              <div className="inline-flex rounded-md bg-[var(--color-fill-2,#f0f0f0)] p-1">
                                <Button
                                  size="small"
                                  type={conn.mode === 'instance' ? 'primary' : 'text'}
                                  onClick={() =>
                                    patchConn({
                                      mode: 'instance',
                                      instanceId: conn.instanceId || instances[0]?.id,
                                      nodeId: conn.nodeId || instances.find((item) => item.id === (conn.instanceId || instances[0]?.id))?.node_id
                                    })
                                  }
                                >
                                  {t('monitor.integrations.sqlDebugInstance')}
                                </Button>
                                <Button
                                  size="small"
                                  type={conn.mode === 'temp' ? 'primary' : 'text'}
                                  onClick={() => patchConn({ mode: 'temp', nodeId: conn.nodeId || nodes[0]?.id })}
                                >
                                  {t('monitor.integrations.sqlDebugTemp')}
                                </Button>
                              </div>
                              </div>
                            ) : null}
                            {instances.length > 0 && conn.mode === 'instance' ? (
                              <div className="rounded-md border border-[var(--color-border)] p-3">
                              <div className="mb-3 text-[13px] font-medium text-[var(--color-text-1)]">{t('monitor.integrations.sqlDebugConfigConnection')}</div>
                              <div className="grid grid-cols-2 gap-x-4 gap-y-3">
                                <div className="min-w-0">
                                  <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugInstanceLabel')}</div>
                                  <Select
                                    className="w-full"
                                    value={conn.instanceId}
                                    options={instances.map((item) => ({
                                      value: item.id,
                                      label: [item.name, [item.host, item.port].filter(Boolean).join(':'), item.database]
                                        .filter(Boolean)
                                        .join(' · ')
                                    }))}
                                    onChange={(value) => {
                                      const picked = instances.find((item) => item.id === value);
                                      patchConn({ instanceId: value, nodeId: picked?.node_id || conn.nodeId });
                                    }}
                                  />
                                  <div className="mt-1 text-[12px] text-[var(--color-text-3)]">
                                    {t('monitor.integrations.sqlDebugInstanceHint')}
                                  </div>
                                </div>
                              </div>
                              </div>
                            ) : (
                              <div className="flex flex-col gap-3">
                                <div className="rounded-md border border-[var(--color-border)] p-3">
                                <div className="mb-2 text-[13px] font-medium text-[var(--color-text-1)]">{t('monitor.integrations.credentialPick', '凭据')}</div>
                                <div className="grid grid-cols-2 gap-x-4">
                                  <div className="min-w-0">
                                  {/* 凭据下拉与刷新按钮都在 CredentialPicker 内部一行排列，这里限制在本列宽度内，刷新按钮不伸出字段外。 */}
                                  <div className="w-full" aria-label={t('monitor.integrations.credentialPick', '凭据')}>
                                  <CredentialPicker
                                    category="database"
                                    types={['sql']}
                                    value={conn.credentialId || MANUAL_CREDENTIAL_VALUE}
                                    manualOption={{
                                      value: MANUAL_CREDENTIAL_VALUE,
                                      label: t('monitor.integrations.credentialManual', '手动填写'),
                                      searchText: t('monitor.integrations.credentialManual', '手动填写'),
                                      groupLabel: t('monitor.integrations.credentialSaved', '已有凭据'),
                                      emptyText: t('monitor.integrations.credentialEmpty', '暂无凭据')
                                    }}
                                    onChange={(next) =>
                                      patchConn({ credentialId: !next || next === MANUAL_CREDENTIAL_VALUE ? '' : String(next) })
                                    }
                                  />
                                  </div>
                                  {conn.credentialId ? (
                                    <div className="mt-1 text-[12px] text-[var(--color-text-3)]">
                                      {t('monitor.integrations.credentialVaultManagedHint', '密码由凭据库管理')}
                                    </div>
                                  ) : null}
                                  </div>
                                </div>
                                </div>
                                <div className="rounded-md border border-[var(--color-border)] p-3">
                                <div className="mb-3 text-[13px] font-medium text-[var(--color-text-1)]">{t('monitor.integrations.sqlDebugConfigConnection')}</div>
                                <div className="flex flex-col gap-3">
                                  <div className="grid grid-cols-[minmax(0,1.6fr)_8rem_minmax(0,1fr)] gap-x-3">
                                    <label className="block min-w-0">
                                      <FieldLabel required text={t('monitor.integrations.sqlDebugHost')} />
                                      <Input value={conn.host} onChange={(event) => patchConn({ host: event.target.value })} />
                                    </label>
                                    <label className="block min-w-0">
                                      <FieldLabel required text={t('monitor.integrations.sqlDebugPort')} />
                                      <Input value={conn.port} onChange={(event) => patchConn({ port: event.target.value })} />
                                    </label>
                                    <label className="block min-w-0">
                                      <FieldLabel text={databaseFieldLabel} />
                                      <Input value={conn.database} onChange={(event) => patchConn({ database: event.target.value })} />
                                    </label>
                                  </div>
                                  {conn.credentialId ? null : (
                                    <div className="grid grid-cols-2 gap-x-3">
                                      <label className="block min-w-0">
                                        <FieldLabel required text={t('monitor.integrations.sqlDebugUsername')} />
                                        <Input value={conn.username} autoComplete="off" name="custom-sql-debug-username" onChange={(event) => patchConn({ username: event.target.value })} />
                                      </label>
                                      <label className="block min-w-0">
                                        <FieldLabel text={t('monitor.integrations.sqlDebugPassword')} />
                                        <Input.Password
                                          value={conn.password}
                                          autoComplete="new-password"
                                          name="custom-sql-debug-password"
                                          onChange={(event) => patchConn({ password: event.target.value })}
                                        />
                                      </label>
                                    </div>
                                  )}
                                </div>
                                </div>
                              </div>
                            )}
                          </div>

                    </Modal>
                  );
                })()}
                </div>
              </div>
            )}
          </Form.List>
          <div className="mt-4 flex justify-end">
            <Button type="primary" loading={saving} onClick={handleSave}>
              {t('common.save')}
            </Button>
          </div>
        </Form>
      </div>
    </Spin>
  );
};

const DebugResultBlock = ({
  result,
  stale,
  t,
  errorTitle
}: {
  result?: DebugResult | null;
  stale: boolean;
  t: (key: string, fallback?: string, values?: Record<string, string | number>) => string;
  errorTitle: (errorType?: string) => string;
}) => {
  const columns = result?.columns || [];
  const rows = result?.rows || [];
  const duration = result?.duration_ms == null ? '' : `${Math.round(Number(result.duration_ms))} ms`;
  const [pageSize, setPageSize] = useState(10);
  const [columnWidths, setColumnWidths] = useState<Record<string, number>>({});
  const scrollRows = pageSize > 10;
  return (
    <div className="mt-2 max-w-full">
      {result ? (
        <div className="text-[13px]">
        {stale ? (
          <span className="text-[#faad14]">{t('monitor.integrations.sqlDebugStale')}</span>
        ) : result.success ? (
          <span className="text-[#1ac44a]">
            {t('monitor.integrations.sqlDebugSuccess')}
            {duration ? ` · ${t('monitor.integrations.sqlDebugDuration')} ${duration}` : ''}
            {` · ${t('monitor.integrations.sqlDebugRows')} ${result.row_count ?? rows.length} ${t('monitor.integrations.sqlDebugRowUnit')}`}
          </span>
        ) : (
          <span className="text-[#ff4d4f]">{t('monitor.integrations.sqlDebugFailed')}</span>
        )}
        </div>
      ) : null}
      {result ? (
      <div className="mt-3 max-w-full overflow-x-auto">
      {stale ? null : !result.success ? (
        <div className="rounded-md border border-[#ffccc7] bg-[#fff2f0] px-3 py-2">
          {errorTitle(result.error_type) ? (
            <div className="font-medium text-[#ff4d4f]">{errorTitle(result.error_type)}</div>
          ) : null}
          <div className="whitespace-pre-wrap text-[13px] text-[var(--color-text-2)]">{result.error}</div>
        </div>
      ) : (
        <div>
          {result.empty || (result.row_count ?? rows.length) === 0 ? (
            <div className="mb-2 text-[13px] text-[#ad6800]">{t('monitor.integrations.sqlDebugEmpty')}</div>
          ) : null}
          {columns.length ? (
            <Table
              size="small"
              pagination={rows.length > 10 ? {
                pageSize,
                hideOnSinglePage: false,
                showSizeChanger: true,
                pageSizeOptions: ['10', '20', '50', '100'],
                size: 'small',
                onChange: (_page, size) => setPageSize(size),
                onShowSizeChange: (_page, size) => setPageSize(size)
              } : false}
              scroll={scrollRows ? { x: 'max-content', y: 320 } : { x: 'max-content' }}
              tableLayout="fixed"
              components={{ header: { cell: ResizableTitle } }}
              className={RESIZE_HANDLE_CLASS}
              rowKey={(_, index) => String(index)}
              dataSource={rows.map((row, index) => {
                const record: Record<string, any> = { key: index };
                columns.forEach((column, columnIndex) => {
                  record[column] = row?.[columnIndex];
                });
                return record;
              })}
              columns={withResizableColumns(columns.map((column) => ({
                title: column,
                dataIndex: column,
                key: column,
                width: 160,
                render: (value: any) => (value === null || value === undefined ? '' : String(value))
              })), columnWidths, setColumnWidths)}
            />
          ) : null}
        </div>
      )}
      </div>
      ) : null}
    </div>
  );
};

export default SqlCollectEditor;
