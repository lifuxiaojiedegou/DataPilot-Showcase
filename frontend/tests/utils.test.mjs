import assert from 'node:assert/strict';
import test from 'node:test';

import {
  formatWanNumber,
  isMonetaryColumn,
  resolveImportOptionsSubmission,
  resolveTableColumnScaling,
} from '../src/utils.ts';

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
