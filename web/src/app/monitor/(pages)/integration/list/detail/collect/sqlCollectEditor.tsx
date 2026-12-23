'use client';

import React, { useEffect, useMemo, useState } from 'react';
import { Button, Cascader, Form, Input, Select, Spin, Table, Tooltip, message } from 'antd';
import { PlusOutlined, QuestionCircleOutlined } from '@ant-design/icons';
import useIntegrationApi from '@/app/monitor/api/integration';
import { useCommon } from '@/app/monitor/context/common';
import { findCascaderPath } from '@/app/monitor/utils/common';
import { useTranslation } from '@/utils/i18n';

interface SqlCollectEditorProps {
  pluginId: string;
}

interface DebugInstance {
  id: string;
  name: string;
  host: string;
  port: string;
  database: string;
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
}

interface QueryDebugState {
  panelOpen: boolean;
  mode: 'instance' | 'temp';
  instanceId?: string;
  nodeId?: string;
  host: string;
  port: string;
  database: string;
  username: string;
  password: string;
  running: boolean;
  result?: DebugResult | null;
  requestError?: string;
  sqlAtDebug?: string;
}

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
  unit: [] as Array<string | number>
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

const SqlCollectEditor = ({ pluginId }: SqlCollectEditorProps) => {
  const { t, locale } = useTranslation();
  const { getSqlCollectTemplate, updateSqlCollectTemplate, getSqlDebugTargets, debugSqlQuery } = useIntegrationApi();
  const commonContext = useCommon();
  const [form] = Form.useForm();
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [dbType, setDbType] = useState('');
  const [instances, setInstances] = useState<DebugInstance[]>([]);
  const [nodes, setNodes] = useState<DebugNode[]>([]);
  const [debugState, setDebugState] = useState<Record<string, QueryDebugState>>({});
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
      });
  }, [pluginId]);

  const toForm = (queries: any[] = [], units: any[] = unitList) =>
    queries.map((query) => ({
      query_id: query.query_id || '',
      sql: query.sql || '',
      label_columns: splitColumns(query.label_columns),
      metrics: (query.metrics || []).map((metric: any) => ({
        metric_id: metric.metric_id || '',
        value_column: metric.value_column || '',
        metric_type: metric.metric_type || 'gauge',
        display_name: metric.display_name || '',
        help: metric.help || '',
        unit: metric.unit ? findCascaderPath(units, String(metric.unit)) : []
      }))
    }));

  const toPayload = (queries: any[] = []) => ({
    queries: queries.map((query) => ({
      query_id: (query.query_id || '').trim(),
      sql: query.sql || '',
      label_columns: splitColumns(query.label_columns),
      metrics: (query.metrics || []).map((metric: any) => ({
        metric_id: (metric.metric_id || '').trim(),
        value_column: (metric.value_column || '').trim(),
        metric_type: metric.metric_type || 'gauge',
        display_name: (metric.display_name || '').trim(),
        help: (metric.help || '').trim(),
        unit: unitLeaf(metric.unit)
      }))
    }))
  });

  const handleSave = async () => {
    const values = await form.validateFields();
    setSaving(true);
    try {
      const data = await updateSqlCollectTemplate(pluginId, toPayload(values.queries));
      setDbType(data?.db_type || dbType);
      form.setFieldsValue({ queries: toForm(data?.queries) });
      message.success(t('monitor.integrations.collectSaveSuccess'));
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

  const blankDebug = (hasInstances: boolean): QueryDebugState => ({
    panelOpen: false,
    mode: hasInstances ? 'instance' : 'temp',
    instanceId: instances[0]?.id,
    nodeId: hasInstances ? instances[0]?.node_id : nodes[0]?.id,
    host: '',
    port: dbType === 'postgres' ? '5432' : dbType === 'mysql' ? '3306' : dbType === 'mssql' ? '1433' : dbType === 'oracle' ? '1521' : '',
    database: '',
    username: '',
    password: '',
    running: false,
    result: null
  });

  const openDebug = (key: string) => {
    const existing = debugState[key];
    if (existing) {
      patchDebug(key, { panelOpen: true });
      return;
    }
    setDebugState((current) => ({
      ...current,
      [key]: { ...blankDebug(instances.length > 0), panelOpen: true }
    }));
  };

  const startDebug = async (key: string, queryIndex: number) => {
    const query = form.getFieldValue(['queries', queryIndex]) || {};
    const sql = String(query.sql || '').trim();
    if (!sql) {
      message.error(t('common.required'));
      return;
    }
    const state = debugState[key] || blankDebug(instances.length > 0);
    const mode = instances.length === 0 ? 'temp' : state.mode;
    if (mode === 'instance' && !state.instanceId) {
      message.error(t('monitor.integrations.sqlDebugInstanceLabel'));
      return;
    }
    if (mode === 'temp' && (!state.host.trim() || !state.username.trim() || !state.nodeId)) {
      message.error(t('common.required'));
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
        label_columns: splitColumns(query.label_columns),
        value_columns: (query.metrics || []).map((metric: any) => metric?.value_column).filter(Boolean),
        node_id: state.nodeId || ''
      };
      if (mode === 'instance') {
        payload.instance_id = state.instanceId;
      } else {
        payload.host = state.host;
        payload.port = state.port;
        payload.database = state.database;
        payload.username = state.username;
        payload.password = state.password;
      }
      const data = await debugSqlQuery(pluginId, payload);
      patchDebug(key, {
        running: false,
        panelOpen: false,
        result: data,
        sqlAtDebug: sql,
        password: mode === 'temp' ? state.password : ''
      });
    } catch (error: any) {
      patchDebug(key, {
        running: false,
        panelOpen: false,
        sqlAtDebug: sql,
        result: {
          success: false,
          error_type: 'sql',
          error: error?.message || t('common.operationFailed')
        }
      });
    }
  };

  const stale = (key: string, sql: string) => {
    const state = debugState[key];
    if (!state?.result || state.sqlAtDebug == null) return false;
    return String(sql || '').trim() !== String(state.sqlAtDebug || '').trim();
  };
  const querySql = (queryIndex: number) =>
    String(watchedQueries?.[queryIndex]?.sql ?? form.getFieldValue(['queries', queryIndex, 'sql']) ?? '');

  const applyColumn = (queryIndex: number, key: string, column: string, as: 'dimension' | 'value') => {
    const sql = form.getFieldValue(['queries', queryIndex, 'sql']);
    if (stale(key, sql)) return;
    if (as === 'dimension') {
      const current = splitColumns(form.getFieldValue(['queries', queryIndex, 'label_columns']));
      if (!current.includes(column)) {
        form.setFieldValue(['queries', queryIndex, 'label_columns'], [...current, column]);
      }
      return;
    }
    const metrics = [...(form.getFieldValue(['queries', queryIndex, 'metrics']) || [])];
    if (metrics.some((metric: any) => metric?.value_column === column)) return;
    const blankIndex = metrics.findIndex((metric: any) => !metric?.value_column && !metric?.metric_id);
    const next = {
      ...emptyMetric(),
      value_column: column,
      metric_id: column
    };
    if (blankIndex >= 0) metrics[blankIndex] = { ...metrics[blankIndex], ...next };
    else metrics.push(next);
    form.setFieldValue(['queries', queryIndex, 'metrics'], metrics);
  };

  const errorTitle = (errorType?: string) => {
    if (errorType === 'connect') return t('monitor.integrations.sqlDebugErrConnect');
    if (errorType === 'missing_columns') return t('monitor.integrations.sqlDebugErrMissing');
    if (errorType === 'timeout') return t('monitor.integrations.sqlDebugErrTimeout');
    if (errorType === 'sql') return t('monitor.integrations.sqlDebugErrSql');
    return '';
  };

  const dbLabel = DB_LABELS[dbType] || dbType;
  const databaseFieldLabel =
    dbType === 'oracle' ? t('monitor.integrations.sqlDebugServiceName') : t('monitor.integrations.sqlDebugDatabase');

  return (
    <Spin spinning={loading}>
      <div className="px-[10px] h-[calc(100vh-270px)] overflow-y-auto">
        <div className="mb-4">
          <div className="mb-2 text-[20px] font-semibold text-[var(--color-text-1)]">
            {t('monitor.integrations.collect')}
          </div>
          <div className="text-[14px] text-[var(--color-text-2)]">
            {t('monitor.integrations.sqlTemplateHint')}
            {dbLabel ? ` ${t('monitor.integrations.sqlCurrentDatabase')}：${dbLabel}` : ''}
          </div>
        </div>
        <Form form={form} layout="vertical" initialValues={{ queries: [emptyQuery()] }}>
          <Form.List name="queries">
            {(queryFields, { add, remove }) => (
              <div className="flex flex-col gap-4">
                {queryFields.map((queryField, queryIndex) => {
                  const key = String(queryField.key);
                  const state = debugState[key];
                  return (
                    <div key={queryField.key} className="rounded-md border border-[var(--color-border)] bg-[var(--color-bg-1)] p-4">
                      <div className="mb-3 flex items-start justify-between gap-3">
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
                          rules={[{ required: true, message: t('common.required') }]}
                        >
                          <Input className="w-[260px]" placeholder="pending_orders" />
                        </Form.Item>
                        <div className="flex items-center gap-3 pt-[30px]">
                          <Button type="primary" loading={!!state?.running} onClick={() => openDebug(key)}>
                            {state?.running
                              ? t('monitor.integrations.trialRunSpinning')
                              : state?.result
                                ? t('monitor.integrations.reTrialRun')
                                : t('monitor.integrations.trialRun')}
                          </Button>
                          <Button type="link" danger onClick={() => remove(queryField.name)}>
                            {t('monitor.integrations.sqlRemoveQuery')}
                          </Button>
                        </div>
                      </div>
                      <Form.Item
                        label={t('monitor.integrations.sqlQuery')}
                        name={[queryField.name, 'sql']}
                        rules={[{ required: true, message: t('common.required') }]}
                      >
                        <Input.TextArea
                          rows={6}
                          className="font-mono"
                          style={{ fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace' }}
                          placeholder="SELECT region, status, pending_count, amount FROM orders"
                        />
                      </Form.Item>

                      {state?.panelOpen ? (
                        <div className="mb-4 rounded-md border border-[var(--color-border)] bg-[var(--color-fill-1,#fafafa)] p-4">
                          <div className="text-[14px] font-medium">{t('monitor.integrations.sqlDebugPanelTitle')}</div>
                          <div className="mb-3 text-[12px] text-[var(--color-text-3)]">
                            {t('monitor.integrations.sqlDebugPanelHint')}
                          </div>
                          {instances.length > 0 ? (
                            <div className="mb-3 inline-flex rounded-md bg-[var(--color-fill-2,#f0f0f0)] p-1">
                              <Button
                                size="small"
                                type={state.mode === 'instance' ? 'primary' : 'text'}
                                onClick={() =>
                                  patchDebug(key, {
                                    mode: 'instance',
                                    instanceId: state.instanceId || instances[0]?.id,
                                    nodeId: state.nodeId || instances.find((item) => item.id === (state.instanceId || instances[0]?.id))?.node_id
                                  })
                                }
                              >
                                {t('monitor.integrations.sqlDebugInstance')}
                              </Button>
                              <Button
                                size="small"
                                type={state.mode === 'temp' ? 'primary' : 'text'}
                                onClick={() => patchDebug(key, { mode: 'temp', nodeId: state.nodeId || nodes[0]?.id })}
                              >
                                {t('monitor.integrations.sqlDebugTemp')}
                              </Button>
                            </div>
                          ) : null}
                          {instances.length > 0 && state.mode === 'instance' ? (
                            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                              <div>
                                <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugInstanceLabel')}</div>
                                <Select
                                  className="w-full"
                                  value={state.instanceId}
                                  options={instances.map((item) => ({
                                    value: item.id,
                                    label: [item.name, [item.host, item.port].filter(Boolean).join(':'), item.database]
                                      .filter(Boolean)
                                      .join(' · ')
                                  }))}
                                  onChange={(value) => {
                                    const picked = instances.find((item) => item.id === value);
                                    patchDebug(key, { instanceId: value, nodeId: picked?.node_id || state.nodeId });
                                  }}
                                />
                                <div className="mt-1 text-[12px] text-[var(--color-text-3)]">
                                  {t('monitor.integrations.sqlDebugInstanceHint')}
                                </div>
                              </div>
                              <div>
                                <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugNode')}</div>
                                <Select
                                  className="w-full"
                                  value={state.nodeId}
                                  options={nodes.map((node) => ({ value: node.id, label: node.name }))}
                                  onChange={(value) => patchDebug(key, { nodeId: value })}
                                />
                                <div className="mt-1 text-[12px] text-[var(--color-text-3)]">
                                  {t('monitor.integrations.sqlDebugNodeHint')}
                                </div>
                              </div>
                            </div>
                          ) : (
                            <div>
                              {instances.length === 0 ? null : (
                                <div className="mb-2 text-[12px] text-[var(--color-text-3)]">
                                  {t('monitor.integrations.sqlDebugTempHint')}
                                </div>
                              )}
                              {instances.length === 0 ? (
                                <div className="mb-2 text-[12px] text-[var(--color-text-3)]">
                                  {t('monitor.integrations.sqlDebugTempHint')}
                                </div>
                              ) : null}
                              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                <label className="block">
                                  <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugHost')}</div>
                                  <Input value={state.host} onChange={(event) => patchDebug(key, { host: event.target.value })} />
                                </label>
                                <label className="block">
                                  <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugPort')}</div>
                                  <Input value={state.port} onChange={(event) => patchDebug(key, { port: event.target.value })} />
                                </label>
                                <label className="block">
                                  <div className="mb-1 text-[13px]">{databaseFieldLabel}</div>
                                  <Input value={state.database} onChange={(event) => patchDebug(key, { database: event.target.value })} />
                                </label>
                                <label className="block">
                                  <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugUsername')}</div>
                                  <Input value={state.username} onChange={(event) => patchDebug(key, { username: event.target.value })} />
                                </label>
                                <label className="block">
                                  <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugPassword')}</div>
                                  <Input.Password
                                    value={state.password}
                                    onChange={(event) => patchDebug(key, { password: event.target.value })}
                                  />
                                </label>
                                <label className="block">
                                  <div className="mb-1 text-[13px]">{t('monitor.integrations.sqlDebugNode')}</div>
                                  <Select
                                    className="w-full"
                                    value={state.nodeId}
                                    options={nodes.map((node) => ({ value: node.id, label: node.name }))}
                                    onChange={(value) => patchDebug(key, { nodeId: value })}
                                  />
                                </label>
                              </div>
                            </div>
                          )}
                          <div className="mt-4 flex justify-end gap-2">
                            <Button onClick={() => patchDebug(key, { panelOpen: false })}>
                              {t('monitor.integrations.sqlDebugCancel')}
                            </Button>
                            <Button type="primary" loading={state.running} onClick={() => startDebug(key, queryIndex)}>
                              {state.running ? t('monitor.integrations.trialRunSpinning') : t('monitor.integrations.sqlDebugStart')}
                            </Button>
                          </div>
                        </div>
                      ) : null}

                      <Form.Item
                        label={t('monitor.integrations.sqlLabelColumns')}
                        name={[queryField.name, 'label_columns']}
                        extra={t('monitor.integrations.sqlDimensionHint')}
                      >
                        <Select mode="tags" tokenSeparators={[',', ' ']} placeholder="region, status" />
                      </Form.Item>

                      <div className="mb-2 text-[14px] font-medium">{chinese ? '指标' : 'Metrics'}</div>
                      <Form.List name={[queryField.name, 'metrics']}>
                        {(metricFields, metricOps) => (
                          <div>
                            <div className="overflow-x-auto">
                              <div className="grid min-w-[960px] grid-cols-[1.1fr_1.1fr_1.1fr_0.9fr_0.9fr_1.4fr_64px] gap-2 border-b border-[var(--color-border)] pb-2 text-[13px] text-[var(--color-text-2)]">
                                <div>{t('monitor.integrations.sqlValueColumn')}</div>
                                <div>{t('monitor.integrations.sqlMetricId')}</div>
                                <div>{t('monitor.integrations.sqlDisplayName')}</div>
                                <div>{t('monitor.integrations.sqlMetricType')}</div>
                                <div>{t('monitor.integrations.sqlUnit')}</div>
                                <div>{t('monitor.integrations.sqlHelp')}</div>
                                <div />
                              </div>
                              {metricFields.map((metricField) => {
                                const valueColumn = form.getFieldValue(['queries', queryField.name, 'metrics', metricField.name, 'value_column']);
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
                                  <div key={metricField.key}>
                                    <div className="grid min-w-[960px] grid-cols-[1.1fr_1.1fr_1.1fr_0.9fr_0.9fr_1.4fr_64px] items-start gap-2 py-2">
                                      <Form.Item
                                        className="mb-0"
                                        name={[metricField.name, 'value_column']}
                                        rules={[{ required: true, message: t('common.required') }]}
                                      >
                                        <Input />
                                      </Form.Item>
                                      <Form.Item
                                        className="mb-0"
                                        name={[metricField.name, 'metric_id']}
                                        rules={[{ required: true, message: t('common.required') }]}
                                      >
                                        <Input />
                                      </Form.Item>
                                      <Form.Item className="mb-0" name={[metricField.name, 'display_name']}>
                                        <Input />
                                      </Form.Item>
                                      <Form.Item className="mb-0" name={[metricField.name, 'metric_type']}>
                                        <Select
                                          options={[
                                            { value: 'gauge', label: t('monitor.integrations.sqlMetricTypeGauge') },
                                            { value: 'counter', label: t('monitor.integrations.sqlMetricTypeCounter') }
                                          ]}
                                        />
                                      </Form.Item>
                                      <Form.Item className="mb-0" name={[metricField.name, 'unit']}>
                                        <Cascader showSearch allowClear options={unitList} placeholder={chinese ? '无' : 'None'} />
                                      </Form.Item>
                                      <Form.Item className="mb-0" name={[metricField.name, 'help']}>
                                        <Input />
                                      </Form.Item>
                                      <Button type="link" danger onClick={() => metricOps.remove(metricField.name)}>
                                        {t('common.delete')}
                                      </Button>
                                    </div>
                                    {nonNumeric ? (
                                      <div className="pb-2 text-[12px] text-[#ff4d4f]">
                                        {t('monitor.integrations.sqlDebugNonNumeric')}
                                      </div>
                                    ) : null}
                                  </div>
                                );
                              })}
                            </div>
                            <Button type="link" icon={<PlusOutlined />} onClick={() => metricOps.add(emptyMetric())}>
                              {t('monitor.integrations.sqlAddMetric')}
                            </Button>
                          </div>
                        )}
                      </Form.List>

                      {state?.result ? (
                        <DebugResultBlock
                          result={state.result}
                          stale={stale(key, querySql(queryIndex))}
                          labels={splitColumns(form.getFieldValue(['queries', queryField.name, 'label_columns']))}
                          values={(form.getFieldValue(['queries', queryField.name, 'metrics']) || [])
                            .map((metric: any) => metric?.value_column)
                            .filter(Boolean)}
                          onPick={(column, as) => applyColumn(queryField.name, key, column, as)}
                          t={t}
                          errorTitle={errorTitle}
                        />
                      ) : null}
                    </div>
                  );
                })}
                <button
                  type="button"
                  className="w-full rounded-md border border-dashed border-[var(--color-border)] py-3 text-[#1677ff]"
                  onClick={() => add(emptyQuery())}
                >
                  + {t('monitor.integrations.sqlAddQuery')}
                </button>
              </div>
            )}
          </Form.List>
          <div className="mt-4">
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
  labels,
  values,
  onPick,
  t,
  errorTitle
}: {
  result: DebugResult;
  stale: boolean;
  labels: string[];
  values: string[];
  onPick: (column: string, as: 'dimension' | 'value') => void;
  t: (key: string, fallback?: string) => string;
  errorTitle: (errorType?: string) => string;
}) => {
  const columns = result.columns || [];
  const rows = result.rows || [];
  const duration = result.duration_ms == null ? '' : `${Math.round(Number(result.duration_ms))} ms`;
  return (
    <div className="mt-4 border-t border-[var(--color-border)] pt-3">
      <div className="mb-2 flex items-center justify-between">
        <div className="text-[14px] font-medium">{t('monitor.integrations.sqlDebugResult')}</div>
        {stale ? (
          <span className="text-[13px] text-[#faad14]">{t('monitor.integrations.sqlDebugStale')}</span>
        ) : result.success ? (
          <span className="text-[13px] text-[#1ac44a]">
            {t('monitor.integrations.sqlDebugSuccess')}
            {duration ? ` · ${t('monitor.integrations.sqlDebugDuration')} ${duration}` : ''}
            {` · ${t('monitor.integrations.sqlDebugRows')} ${result.row_count ?? rows.length} ${t('monitor.integrations.sqlDebugRowUnit')}`}
          </span>
        ) : (
          <span className="text-[13px] text-[#ff4d4f]">{t('monitor.integrations.sqlDebugFailed')}</span>
        )}
      </div>
      {stale ? (
        <div className="rounded-md bg-[#fffbe6] px-3 py-2 text-[13px] text-[#ad6800]">
          {t('monitor.integrations.sqlDebugStale')}
        </div>
      ) : !result.success ? (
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
          ) : (
            <div className="mb-2 text-[12px] text-[var(--color-text-3)]">{t('monitor.integrations.sqlDebugPickHint')}</div>
          )}
          <div className="mb-3 flex flex-wrap gap-2">
            {columns.map((column) => {
              const dimension = labels.includes(column);
              const value = values.includes(column);
              return (
                <span key={column} className="inline-flex items-center gap-1 rounded border border-[var(--color-border)] px-2 py-1 text-[12px]">
                  <span>{column}</span>
                  <button
                    type="button"
                    className={dimension ? 'text-[#1677ff]' : 'text-[var(--color-text-3)]'}
                    onClick={() => onPick(column, 'dimension')}
                  >
                    {t('monitor.integrations.sqlDebugAsDimension')}
                  </button>
                  <button
                    type="button"
                    className={value ? 'text-[#1677ff]' : 'text-[var(--color-text-3)]'}
                    onClick={() => onPick(column, 'value')}
                  >
                    {t('monitor.integrations.sqlDebugAsValue')}
                  </button>
                </span>
              );
            })}
          </div>
          {columns.length ? (
            <Table
              size="small"
              pagination={false}
              rowKey={(_, index) => String(index)}
              dataSource={rows.slice(0, 5).map((row, index) => {
                const record: Record<string, any> = { key: index };
                columns.forEach((column, columnIndex) => {
                  record[column] = row?.[columnIndex];
                });
                return record;
              })}
              columns={columns.map((column) => ({
                title: column,
                dataIndex: column,
                render: (value: any) => (value === null || value === undefined ? '' : String(value))
              }))}
            />
          ) : null}
        </div>
      )}
    </div>
  );
};

export default SqlCollectEditor;
