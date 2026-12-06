import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildExportChartSvg,
  pickDefaultChartType,
  shouldShowAxisTick,
  shouldUseHorizontalBar,
} from '../src/chartExport.ts';
import {
  buildFollowupSuggestions,
  extractGuidanceSuggestions,
  formatWanNumber,
  friendlyReasonHint,
  humanizeBlockText,
  isGuidanceQuestion,
  isMonetaryColumn,
  planningFailureCodes,
  resolveImportOptionsSubmission,
  resolveTableColumnScaling,
} from '../src/utils.ts';

test('the composer recognizes only standalone greetings and help', () => {
  for (const question of ['你好！', '  「您好」 ', '在吗？', 'HI', 'Hello 👋', '帮助', '怎么用', '你能做什么？']) {
    assert.equal(isGuidanceQuestion(question), true, question);
    assert.equal(isGuidanceQuestion(`${question}，帮我按品类汇总销售额`), false, question);
  }
  assert.equal(isGuidanceQuestion(' ！👋 '), false);
  assert.equal(isGuidanceQuestion('hi, hello'), false);
});

test('planning failures are ordered by exit sequence and exclude retry and terminal records', () => {
  const event = (event_seq, event_type, status, reason_code) => ({
    event_seq, event_type, status, state: 'PLAN', payload: { reason_code },
  });
  const events = [
    event(10, 'terminal', 'failed', 'SCHEMA_INVALID'),
    event(9, 'exit', 'failed', 'SCHEMA_INVALID'),
    event(6, 'retry', 'retrying', 'POLICY_DENIED'),
    event(7, 'exit', 'retrying', 'POLICY_DENIED'),
    event(4, 'exit', 'retrying', 'POLICY_DENIED'),
    event(4, 'exit', 'retrying', 'POLICY_DENIED'),
  ];
  const expected = ['POLICY_DENIED', 'POLICY_DENIED', 'SCHEMA_INVALID'];
  assert.deepEqual(planningFailureCodes(events), expected);
  assert.deepEqual(planningFailureCodes(events, events.map((e) => ({
    ...e, event: e.event_type, reason_code: e.payload.reason_code,
  }))), expected);
  assert.deepEqual(planningFailureCodes([], events.map((e) => ({
    ...e, event: e.event_type, reason_code: e.payload.reason_code,
  }))), expected);
  assert.deepEqual(planningFailureCodes([]), []);
});

test('failure messages give distinct next steps without exposing raw diagnostics', () => {
  const hint = 'SCHEMA_INVALID: [missing_field] at route. Supply the required field.';
  assert.match(friendlyReasonHint('SCHEMA_INVALID', hint, 'PLAN'), /指标.*分组/);
  assert.match(friendlyReasonHint('SCHEMA_INVALID', hint, 'PROFILE'), /数据表的结构/);
  assert.match(friendlyReasonHint('SCHEMA_INVALID', hint, 'CODEGEN'), /生成沙箱代码/);
  for (const stage of ['PROFILE', 'CODEGEN', 'SELF_HEAL', 'VERIFY', undefined]) {
    const copy = friendlyReasonHint('SCHEMA_INVALID', hint, stage);
    assert.doesNotMatch(copy, /指标|分组|SCHEMA_INVALID|missing_field|\broute\b|Supply/);
    assert.match(copy, /执行详情/);
  }
  assert.match(friendlyReasonHint('POLICY_DENIED', 'Python route requires explicit run-bound approval'), /勾选.*一次性/);
  assert.match(friendlyReasonHint('BUDGET_EXHAUSTED', 'Budget exhausted'), /检查预算/);
  assert.match(friendlyReasonHint('COLUMN_MISMATCH', hint, 'PLAN'), /核对表和列名/);
  assert.match(friendlyReasonHint('CANCELLED', hint), /取消.*重新发送/);
  assert.match(friendlyReasonHint('INTERRUPTED', hint), /中断.*服务已恢复/);
  assert.match(friendlyReasonHint('UNKNOWN_ERROR', hint), /执行详情/);
  for (const code of ['SCHEMA_INVALID', 'COLUMN_MISMATCH', 'CANCELLED', 'INTERRUPTED', 'UNKNOWN_ERROR']) {
    assert.doesNotMatch(friendlyReasonHint(code, hint), /SCHEMA_INVALID|missing_field|\broute\b|Supply/);
  }
});

test('isMonetaryColumn recognizes Chinese currency units without false-matching 人', () => {
  assert.equal(isMonetaryColumn('amount', '人民币'), true);
  assert.equal(isMonetaryColumn('amount', 'CNY'), true);
  assert.equal(isMonetaryColumn('amount', '元'), true);
  assert.equal(isMonetaryColumn('headcount', '人'), false);
  assert.equal(isMonetaryColumn('avg_spend', '人民币/人'), false);
  assert.equal(isMonetaryColumn('avg_spend', '人民币／人'), false);
  assert.equal(isMonetaryColumn('avg_spend', '元/人'), false);
  assert.equal(isMonetaryColumn('avg_spend', '元／人'), false);
  assert.equal(isMonetaryColumn('avg_order', '元／笔'), false);
  assert.equal(isMonetaryColumn('rate', 'bps'), false);
});

test('resolveTableColumnScaling keeps header unit aligned with Wan cells when first row is null', () => {
  const rows = [
    { store: 'A', amount: null },
    { store: 'B', amount: '10000.00' },
  ];
  const wanMeta = resolveTableColumnScaling(['store', 'amount'], rows, { amount: 'CNY' }, 'wan');
  assert.equal(wanMeta.amount.hasNumeric, true);
  assert.equal(wanMeta.amount.isMonetary, true);
  assert.equal(wanMeta.amount.useWan, true);
  assert.equal(wanMeta.amount.headerUnit, '万元 · CNY');
  assert.equal(formatWanNumber(rows[1].amount)?.display, '1.00');

  const exactMeta = resolveTableColumnScaling(['store', 'amount'], rows, { amount: 'CNY' }, 'exact');
  assert.equal(exactMeta.amount.useWan, false);
  assert.equal(exactMeta.amount.headerUnit, 'CNY');

  const allNullMeta = resolveTableColumnScaling(
    ['store', 'amount'],
    [{ store: 'A', amount: null }],
    { amount: 'CNY' },
    'wan',
  );
  assert.equal(allNullMeta.amount.hasNumeric, false);
  assert.equal(allNullMeta.amount.useWan, false);
  assert.equal(allNullMeta.amount.headerUnit, 'CNY');
});

test('resolveImportOptionsSubmission preserves out-of-window bindings when preview columns are truncated', () => {
  const truncated = resolveImportOptionsSubmission({
    activeHeaderCount: 30,
    isHeaderInPreview: true,
    truncatedCols: true,
    textColumns: ['c01', 'c31'],
    publishedAtColumn: 'c32',
  });
  assert.deepEqual(truncated, {
    text_columns: ['c01', 'c31'],
    published_at_column: 'c32',
  });

  const nonTruncated = resolveImportOptionsSubmission({
    activeHeaderCount: 4,
    isHeaderInPreview: true,
    truncatedCols: false,
    textColumns: ['c01', 'c31'],
    publishedAtColumn: 'c31',
  });
  assert.deepEqual(nonTruncated, {
    text_columns: ['c01'],
    published_at_column: null,
  });

  const cleared = resolveImportOptionsSubmission({
    activeHeaderCount: 30,
    isHeaderInPreview: true,
    truncatedCols: true,
    textColumns: [],
    publishedAtColumn: null,
  });
  assert.deepEqual(cleared, {
    text_columns: [],
    published_at_column: null,
  });

  const mutuallyExclusive = resolveImportOptionsSubmission({
    activeHeaderCount: 30,
    isHeaderInPreview: true,
    truncatedCols: true,
    textColumns: ['c31'],
    publishedAtColumn: 'c31',
  });
  assert.deepEqual(mutuallyExclusive, {
    text_columns: ['c31'],
    published_at_column: null,
  });
});

test('humanizeBlockText maps internal column IDs and booleans to readable labels', () => {
  const labels = { c01: 'order_date', c04: 'amount_cny', c05: 'is_refunded' };
  const raw = '验证级别 verified_dsl。筛选条件为 c01 ≥ "2026-03-12"，c05 = false。分组为 c01。';
  assert.equal(
    humanizeBlockText(raw, labels),
    '验证级别 verified_dsl。筛选条件为 order_date ≥ "2026-03-12"，is_refunded = 否。分组为 order_date。',
  );
});

test('extractGuidanceSuggestions parses numbered overview recommendations', () => {
  const guidance = '这张表有 10 行。你可以先试试：\n1. 按「category」汇总「amount_cny」\n2. 按「region」对比「amount_cny」的分布\n3. 按「order_date」画「amount_cny」的趋势图\n你想先看哪一个？';
  assert.deepEqual(extractGuidanceSuggestions(guidance), [
    '按「category」汇总「amount_cny」',
    '按「region」对比「amount_cny」的分布',
    '按「order_date」画「amount_cny」的趋势图',
  ]);
});

test('buildFollowupSuggestions skips already-used dimensions and current question', () => {
  const datasets = [{
    dataset_id: 'sales',
    cached_profile: {
      columns: [
        { id: 'c01', label: 'order_date', kind: 'date' },
        { id: 'c02', label: 'category', kind: 'text' },
        { id: 'c03', label: 'region', kind: 'text' },
        { id: 'c04', label: 'amount_cny', kind: 'integer' },
        { id: 'c05', label: 'is_refunded', kind: 'boolean' },
      ],
    },
  }];
  const labels = { c01: 'order_date', c02: 'category', c03: 'region', c04: 'amount_cny', c05: 'is_refunded' };
  const chips = buildFollowupSuggestions({
    datasets,
    hasChart: false,
    basisCard: { filters: [{ column_id: 'c01', operator: 'gte', value: '2026-03-12' }] },
    columnLabels: labels,
  });
  assert.deepEqual(chips, [
    '看整张表的全量数据',
    '按「order_date」画「amount_cny」的趋势图',
    '按「category」汇总「amount_cny」',
  ]);

  const afterCategory = buildFollowupSuggestions({
    datasets,
    hasChart: false,
    basisCard: { filters: [] },
    columnLabels: labels,
    currentQuestion: '按「category」汇总「amount_cny」',
    usedColumns: ['c02', 'total_amount'],
  });
  assert.deepEqual(afterCategory, [
    '按「order_date」画「amount_cny」的趋势图',
    '按「region」汇总「amount_cny」',
    '排除退款订单重算',
  ]);

  const afterDateChartFollowingCategory = buildFollowupSuggestions({
    datasets,
    hasChart: true,
    basisCard: { filters: [] },
    columnLabels: labels,
    currentQuestion: '按「order_date」画「amount_cny」的趋势图',
    askedQuestions: [
      '按「category」汇总「amount_cny」',
      '按「order_date」画「amount_cny」的趋势图',
    ],
    usedColumns: ['c01', 'amount_cny'],
  });
  assert.deepEqual(afterDateChartFollowingCategory, [
    '按「region」汇总「amount_cny」',
    '排除退款订单重算',
  ]);
});

test('pickDefaultChartType separates part-of-whole shares from rates and margins', () => {
  // Composition share summing to ~100% -> pie
  assert.equal(
    pickDefaultChartType({
      labels: ['智能家电', '美妆个护', '数码配件', '健康食品', '家居生活'],
      values: [58.16, 15.54, 9.54, 8.65, 8.11],
      yField: 'share_pct',
      unit: '%',
      question: '各品类销售额占总销售额的百分比是多少？',
      canPie: true,
      canLine: true,
    }),
    'pie',
  );

  // Gross margin % across categories (rates, sum > 100%) -> bar, NOT pie
  assert.equal(
    pickDefaultChartType({
      labels: ['智能家电', '美妆个护', '家居生活', '健康食品', '数码配件'],
      values: [38.72, 62.94, 53.43, 48.78, 42.93],
      yField: 'gross_margin_pct',
      unit: '%',
      question: '计算各品类的总毛利和毛利率，看看哪个品类最赚钱、哪个毛利率最高',
      canPie: true,
      canLine: true,
    }),
    'bar',
  );

  // Refund rate % (even if sum <= 100%) -> bar, NOT pie
  assert.equal(
    pickDefaultChartType({
      labels: ['抖音直播', '天猫旗舰店', '京东自营'],
      values: [20.5, 4.2, 1.8],
      yField: 'refund_rate_pct',
      unit: '%',
      question: '对比各渠道退款率',
      canPie: true,
      canLine: true,
    }),
    'bar',
  );

  // Explicit pie request always respected when canPie is true
  assert.equal(
    pickDefaultChartType({
      labels: ['智能家电', '美妆个护'],
      values: [38.72, 62.94],
      yField: 'gross_margin_pct',
      unit: '%',
      question: '画个饼图看看',
      canPie: true,
      canLine: true,
    }),
    'pie',
  );

  // ISO dates -> line
  assert.equal(
    pickDefaultChartType({
      labels: ['2026-01-01', '2026-02-01', '2026-03-01'],
      values: [100, 120, 180],
      yField: 'revenue_total',
      unit: 'CNY',
      question: '按月看销售额',
      canPie: true,
      canLine: true,
    }),
    'line',
  );
});

test('buildExportChartSvg produces standalone escaped SVG without CSS custom properties', () => {
  for (const chartType of ['bar', 'line', 'pie']) {
    const { svg, width, height } = buildExportChartSvg({
      chartType,
      title: '销售额占比',
      unitLabel: '%',
      unit: '%',
      useWan: false,
      points: [
        { label: '食品 & 饮料', value: 58.16, primaryText: '58.16%' },
        { label: '美妆个护', value: 41.84, primaryText: '41.84%' },
      ],
    });
    assert.ok(width > 0 && height > 0);
    assert.ok(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg"'));
    assert.ok(svg.includes('销售额占比（%）'));
    assert.ok(svg.includes('食品 &amp; 饮料'));
    assert.ok(svg.includes('58.16%'));
    assert.equal(svg.includes('var(--'), false, `${chartType} export must not rely on CSS vars`);
  }
});

test('time series and dense charts stay vertical with decimated axis ticks', () => {
  const marchDates = Array.from({ length: 21 }, (_, i) => `2026-03-${String(i + 1).padStart(2, '0')}`);
  assert.equal(shouldUseHorizontalBar(marchDates), false);

  const manyCategories = Array.from({ length: 15 }, (_, i) => `渠道_${i + 1}`);
  assert.equal(shouldUseHorizontalBar(manyCategories), true);

  const twentyFiveCombos = Array.from({ length: 25 }, (_, i) => `华东 · 渠道_${i + 1}`);
  assert.equal(shouldUseHorizontalBar(twentyFiveCombos), false);

  const hugeCategories = Array.from({ length: 40 }, (_, i) => `SKU_${i + 1}`);
  assert.equal(shouldUseHorizontalBar(hugeCategories), false);

  // 139 daily points should show ~8 clean ticks including first & last
  const shown = [];
  for (let i = 0; i < 139; i += 1) {
    if (shouldShowAxisTick(i, 139, 8)) shown.push(i);
  }
  assert.equal(shown[0], 0);
  assert.equal(shown[shown.length - 1], 138);
  assert.ok(shown.length >= 6 && shown.length <= 9, `unexpected tick count: ${shown.length}`);

  // Dense 139-day line & bar export renders without dot clutter or overlapping bar values
  const densePoints = Array.from({ length: 139 }, (_, i) => ({
    label: `2025-10-${String((i % 28) + 1).padStart(2, '0')}`,
    value: (i + 1) * 100,
    primaryText: `${(i + 1) * 100} CNY`,
  }));
  const denseLine = buildExportChartSvg({
    chartType: 'line',
    title: '每日销售额',
    unitLabel: 'CNY',
    unit: 'CNY',
    useWan: false,
    points: densePoints,
  });
  assert.equal(denseLine.svg.includes('<circle '), false);
  const denseBar = buildExportChartSvg({
    chartType: 'bar',
    title: '每日销售额',
    unitLabel: 'CNY',
    unit: 'CNY',
    useWan: false,
    points: densePoints,
  });
  assert.ok(denseBar.height < 500, 'dense bar export must stay compact vertical, not tall horizontal');
});

test('buildFollowupSuggestions does not collide column IDs across multiple datasets', () => {
  const datasets = [
    {
      dataset_id: 'demo_sales',
      cached_profile: {
        columns: [
          { id: 'c01', label: 'order_date', kind: 'date' },
          { id: 'c02', label: 'category', kind: 'text' },
          { id: 'c03', label: 'amount_cny', kind: 'decimal' },
        ],
      },
    },
    {
      dataset_id: 'omni_sales',
      cached_profile: {
        columns: [
          { id: 'c01', label: 'order_id', kind: 'text' },
          { id: 'c02', label: 'order_date', kind: 'date' },
          { id: 'c03', label: 'channel', kind: 'text' },
          { id: 'c04', label: 'region', kind: 'text' },
          { id: 'c08', label: 'revenue_cny', kind: 'decimal' },
        ],
      },
    },
  ];
  // Flat columnLabels where omni_sales's c03="channel" overwrote demo_sales's c03="amount_cny"
  const collidedLabels = { c01: 'order_id', c02: 'order_date', c03: 'channel', c04: 'region', c08: 'revenue_cny' };
  const chips = buildFollowupSuggestions({
    datasets,
    hasChart: true,
    basisCard: { filters: [] },
    columnLabels: collidedLabels,
    currentQuestion: '帮我把每日销售额画个图',
    usedColumns: ['order_date', 'daily_revenue'],
  });
  assert.equal(chips.some((c) => c.includes('汇总「channel」')), false);
  assert.ok(chips.some((c) => c.includes('汇总「revenue_cny」')), `expected revenue_cny in ${JSON.stringify(chips)}`);
});
