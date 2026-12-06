export type ChartType = 'bar' | 'line' | 'pie';

export interface ExportChartPoint {
  label: string;
  value: number;
  primaryText: string;
}

export interface ExportChartSpec {
  chartType: ChartType;
  title: string;
  unitLabel?: string;
  unit?: string | null;
  useWan: boolean;
  points: ExportChartPoint[];
}

export const CHART_PIE_PALETTE: readonly string[] = [
  '#0071e3',
  '#34c759',
  '#ff9500',
  '#af52de',
  '#ff3b30',
  '#5ac8fa',
  '#ff2d55',
  '#5856d6',
  '#30b0c7',
  '#a2845e',
  '#636366',
  '#00c7be',
];

const ISO_DATE_LABEL_RE = /^(\d{4})-(\d{2}-\d{2})$/;
const TIME_SERIES_LABEL_RE = /^\d{4}(?:[-/]\d{2}(?:[-/]\d{2})?|-?Q[1-4]|-W(?:0[1-9]|[1-4]\d|5[0-3]))?$/i;
const RATE_OR_MARGIN_RE =
  /margin|rate|yoy|mom|qoq|毛利率|净利率|利润率|退款率|退货率|转化率|复购率|增长率|折扣率|客单价|同比|环比/i;
const COMPOSITION_RE = /share|占比|份额|构成/i;
const PCT_NAME_RE = /percent|pct|占比|百分比|份额|构成/i;

const FONT_SANS =
  '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif';
const FONT_MONO =
  'ui-monospace, SFMono-Regular, Menlo, Consolas, "PingFang SC", monospace';

export function formatAxisTick(value: number, useWan: boolean): string {
  const scaled = useWan ? value / 10000 : value;
  const abs = Math.abs(scaled);
  if (abs === 0) return '0';
  if (abs >= 1e8) return `${(scaled / 1e8).toFixed(1)}亿`;
  if (!useWan && abs >= 1e4) return `${(scaled / 1e4).toFixed(1)}万`;
  if (abs >= 100) return Math.round(scaled).toLocaleString('en-US');
  return Number(scaled.toFixed(2)).toString();
}

export function truncateLabel(text: string, maxLen: number): string {
  return text.length > maxLen ? `${text.slice(0, maxLen - 1)}…` : text;
}

export function isAllIsoDates(labels: string[]): boolean {
  if (labels.length === 0) return false;
  return labels.every((item) => ISO_DATE_LABEL_RE.test(item.trim()));
}

export function isTimeSeriesLabels(labels: string[]): boolean {
  if (labels.length === 0) return false;
  return labels.every((item) => TIME_SERIES_LABEL_RE.test(item.trim()));
}

export function shouldUseHorizontalBar(labels: string[]): boolean {
  return labels.length > 10 && labels.length <= 16 && !isTimeSeriesLabels(labels);
}

export function shouldShowAxisTick(idx: number, total: number, maxTicks = 8): boolean {
  if (total <= maxTicks) return true;
  if (idx === 0 || idx === total - 1) return true;
  const step = Math.ceil((total - 1) / Math.max(1, maxTicks - 1));
  if (idx % step !== 0) return false;
  return total - 1 - idx >= Math.ceil(step * 0.55);
}

export function formatXAxisLabel(label: string, allLabels: string[], maxLen: number): string {
  if (isAllIsoDates(allLabels)) {
    const years = new Set(allLabels.map((item) => ISO_DATE_LABEL_RE.exec(item.trim())?.[1] ?? ''));
    const match = ISO_DATE_LABEL_RE.exec(label.trim());
    if (match) {
      return years.size === 1 ? match[2] : `${match[1].slice(2)}-${match[2]}`;
    }
  }
  return truncateLabel(label, maxLen);
}

export function describeDonutSlice(
  cx: number,
  cy: number,
  outerR: number,
  innerR: number,
  startAngle: number,
  endAngle: number,
): string {
  const delta = endAngle - startAngle;
  const safeEnd = delta >= Math.PI * 2 - 0.0001 ? startAngle + Math.PI * 2 - 0.001 : endAngle;
  const largeArc = safeEnd - startAngle > Math.PI ? 1 : 0;
  const ox1 = cx + outerR * Math.cos(startAngle);
  const oy1 = cy + outerR * Math.sin(startAngle);
  const ox2 = cx + outerR * Math.cos(safeEnd);
  const oy2 = cy + outerR * Math.sin(safeEnd);
  const ix1 = cx + innerR * Math.cos(safeEnd);
  const iy1 = cy + innerR * Math.sin(safeEnd);
  const ix2 = cx + innerR * Math.cos(startAngle);
  const iy2 = cy + innerR * Math.sin(startAngle);
  return [
    `M ${ox1} ${oy1}`,
    `A ${outerR} ${outerR} 0 ${largeArc} 1 ${ox2} ${oy2}`,
    `L ${ix1} ${iy1}`,
    `A ${innerR} ${innerR} 0 ${largeArc} 0 ${ix2} ${iy2}`,
    'Z',
  ].join(' ');
}

export function pickDefaultChartType(params: {
  labels: string[];
  values: number[];
  yField: string;
  unit?: string | null;
  plotType?: string | null;
  question?: string;
  canPie: boolean;
  canLine: boolean;
}): ChartType {
  const { labels, values, yField, unit, plotType, question, canPie, canLine } = params;
  const q = question ?? '';
  if (canPie && /饼图|环形图|圆饼|\b(?:pie|donut)\b/i.test(q)) return 'pie';
  if (canLine && /折线|曲线|\bline\b/i.test(q)) return 'line';
  if (/柱状|条形|\bbar\b/i.test(q)) return 'bar';

  if (plotType === 'pie' && canPie) return 'pie';
  if (plotType === 'line' && canLine) return 'line';

  if (canLine && isTimeSeriesLabels(labels) && labels.length >= 3) {
    return 'line';
  }

  const combinedText = `${yField} ${q}`;
  const isRateOrMargin = RATE_OR_MARGIN_RE.test(combinedText);
  if (canPie && labels.length <= 8 && !isRateOrMargin) {
    const positiveSum = values.reduce((acc, v) => acc + (v > 0 ? v : 0), 0);
    if (unit === '%' || PCT_NAME_RE.test(yField)) {
      if (positiveSum > 0 && positiveSum <= 105) {
        return 'pie';
      }
    } else if (COMPOSITION_RE.test(combinedText)) {
      return 'pie';
    }
  }
  return 'bar';
}

function escapeXml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function buildExportChartSvg(spec: ExportChartSpec): {
  svg: string;
  width: number;
  height: number;
} {
  const { chartType, title, unitLabel, unit, useWan, points } = spec;
  const fullTitle = unitLabel ? `${title}（${unitLabel}）` : title;
  const headerH = 54;
  const width = 760;

  const headerMarkup = [
    `<text x="28" y="34" font-size="16" font-weight="600" fill="#1d1d1f" font-family='${FONT_SANS}'>${escapeXml(fullTitle)}</text>`,
    `<text x="${width - 28}" y="33" text-anchor="end" font-size="11" fill="#86868b" font-family='${FONT_SANS}'>DataPilot 已验核数据</text>`,
    `<line x1="24" y1="${headerH}" x2="${width - 24}" y2="${headerH}" stroke="#ececf1" stroke-width="1" />`,
  ].join('');

  if (chartType === 'pie') {
    const positiveSum = points.reduce((acc, p) => acc + (p.value > 0 ? p.value : 0), 0);
    const rowH = 34;
    const bodyH = Math.max(296, points.length * rowH + 44);
    const height = headerH + bodyH + 16;
    const cx = 178;
    const cy = headerH + bodyH / 2;
    const outerR = 112;
    const innerR = 62;

    let cursor = -Math.PI / 2;
    const slices = points.map((pt, idx) => {
      const ratio = positiveSum > 0 ? pt.value / positiveSum : 0;
      const startAngle = cursor;
      const endAngle = cursor + ratio * Math.PI * 2;
      cursor = endAngle;
      return {
        pt,
        ratio,
        startAngle,
        endAngle,
        color: CHART_PIE_PALETTE[idx % CHART_PIE_PALETTE.length],
      };
    });

    const topSlice = slices[0] ?? null;
    const sliceMarkup = slices
      .map((s) => {
        const d = describeDonutSlice(cx, cy, outerR, innerR, s.startAngle, s.endAngle);
        return `<path d="${d}" fill="${s.color}" stroke="#ffffff" stroke-width="2" />`;
      })
      .join('');

    const centerMarkup = topSlice
      ? [
          `<text x="${cx}" y="${cy - 6}" text-anchor="middle" font-size="13" font-weight="500" fill="#6e6e73" font-family='${FONT_SANS}'>${escapeXml(truncateLabel(topSlice.pt.label, 9))}</text>`,
          `<text x="${cx}" y="${cy + 17}" text-anchor="middle" font-size="16" font-weight="700" fill="#1d1d1f" font-family='${FONT_MONO}'>${escapeXml(unit === '%' ? topSlice.pt.primaryText : `${(topSlice.ratio * 100).toFixed(1)}%`)}</text>`,
        ].join('')
      : '';

    const legendStartY = headerH + Math.max(26, (bodyH - slices.length * rowH) / 2) + 18;
    const legendMarkup = slices
      .map((s, idx) => {
        const y = legendStartY + idx * rowH;
        const pctSuffix = unit === '%' ? '' : `  (${(s.ratio * 100).toFixed(1)}%)`;
        return [
          `<circle cx="344" cy="${y - 4}" r="5.5" fill="${s.color}" />`,
          `<text x="358" y="${y}" font-size="13" fill="#1d1d1f" font-family='${FONT_SANS}'>${escapeXml(truncateLabel(s.pt.label, 14))}</text>`,
          `<text x="${width - 32}" y="${y}" text-anchor="end" font-size="13" font-weight="600" fill="#1d1d1f" font-family='${FONT_MONO}'>${escapeXml(s.pt.primaryText + pctSuffix)}</text>`,
        ].join('');
      })
      .join('');

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
      `<rect x="0.5" y="0.5" width="${width - 1}" height="${height - 1}" rx="12" fill="#ffffff" stroke="#e5e5ea" />`,
      headerMarkup,
      sliceMarkup,
      centerMarkup,
      legendMarkup,
      `</svg>`,
    ].join('');
    return { svg, width, height };
  }

  const minVal = points.reduce((acc, p) => Math.min(acc, p.value), 0);
  const maxVal = points.reduce((acc, p) => Math.max(acc, p.value), 0);
  const domainMin = Math.min(0, minVal);
  const domainMax = maxVal === domainMin ? domainMin + 1 : Math.max(0, maxVal);
  const span = domainMax - domainMin;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((r) => domainMin + span * r);
  const allLabels = points.map((p) => p.label);

  if (chartType === 'line') {
    const height = headerH + 324;
    const padLeft = 76;
    const padRight = 32;
    const padTop = headerH + 28;
    const padBottom = 52;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const yFor = (v: number) => padTop + ((domainMax - v) / span) * plotH;
    const zeroY = yFor(0);
    const xForIdx = (idx: number) =>
      points.length === 1 ? padLeft + plotW / 2 : padLeft + (idx / (points.length - 1)) * plotW;

    const gridMarkup = ticks
      .map((tick) => {
        const y = yFor(tick);
        return [
          `<line x1="${padLeft}" y1="${y}" x2="${width - padRight}" y2="${y}" stroke="${tick === 0 ? '#d2d2d7' : '#ececf1'}" stroke-width="${tick === 0 ? 1.2 : 1}" />`,
          `<text x="${padLeft - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="#86868b" font-family='${FONT_MONO}'>${escapeXml(formatAxisTick(tick, useWan))}</text>`,
        ].join('');
      })
      .join('');

    const coords = points.map((pt, idx) => ({ pt, idx, cx: xForIdx(idx), cy: yFor(pt.value) }));
    const linePath = coords.map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.cx} ${c.cy}`).join(' ');
    const areaPath =
      coords.length > 0
        ? `${linePath} L ${coords[coords.length - 1].cx} ${zeroY} L ${coords[0].cx} ${zeroY} Z`
        : '';
    const isDense = points.length > 40;
    const showPointValues = points.length <= 10;

    const pointsMarkup = coords
      .map(({ pt, idx, cx, cy }) => {
        const showX = shouldShowAxisTick(idx, points.length, 8);
        const valText = showPointValues
          ? `<text x="${cx}" y="${Math.max(headerH + 16, cy - 10)}" text-anchor="middle" font-size="11" font-weight="600" fill="#1d1d1f" font-family='${FONT_MONO}'>${escapeXml(pt.primaryText)}</text>`
          : '';
        const xText = showX
          ? `<text x="${cx}" y="${height - padBottom + 22}" text-anchor="middle" font-size="11.5" fill="#515154" font-family='${FONT_SANS}'>${escapeXml(formatXAxisLabel(pt.label, allLabels, points.length > 7 ? 8 : 10))}</text>`
          : '';
        const dot = !isDense
          ? `<circle cx="${cx}" cy="${cy}" r="4.5" fill="#ffffff" stroke="#0071e3" stroke-width="2.4" />`
          : '';
        return [dot, valText, xText].join('');
      })
      .join('');

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
      `<defs><linearGradient id="dp-exp-area" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0071e3" stop-opacity="0.20" /><stop offset="100%" stop-color="#0071e3" stop-opacity="0.01" /></linearGradient></defs>`,
      `<rect x="0.5" y="0.5" width="${width - 1}" height="${height - 1}" rx="12" fill="#ffffff" stroke="#e5e5ea" />`,
      headerMarkup,
      gridMarkup,
      areaPath ? `<path d="${areaPath}" fill="url(#dp-exp-area)" />` : '',
      linePath
        ? `<path d="${linePath}" fill="none" stroke="#0071e3" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" />`
        : '',
      pointsMarkup,
      `</svg>`,
    ].join('');
    return { svg, width, height };
  }

  // Bar chart (vertical for <=10, time series, or >25 points; horizontal for 11..25 categories)
  if (!shouldUseHorizontalBar(allLabels)) {
    const height = headerH + 324;
    const padLeft = 76;
    const padRight = 28;
    const padTop = headerH + 28;
    const padBottom = 52;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const yFor = (v: number) => padTop + ((domainMax - v) / span) * plotH;
    const zeroY = yFor(0);
    const step = plotW / Math.max(1, points.length);
    const barW = Math.min(54, Math.max(2, step * (points.length > 40 ? 0.74 : 0.56)));
    const barRx = barW >= 8 ? 6 : barW >= 4 ? 2 : 1;
    const showBarValues = points.length <= 12;

    const gridMarkup = ticks
      .map((tick) => {
        const y = yFor(tick);
        return [
          `<line x1="${padLeft}" y1="${y}" x2="${width - padRight}" y2="${y}" stroke="${tick === 0 ? '#d2d2d7' : '#ececf1'}" stroke-width="${tick === 0 ? 1.2 : 1}" />`,
          `<text x="${padLeft - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="#86868b" font-family='${FONT_MONO}'>${escapeXml(formatAxisTick(tick, useWan))}</text>`,
        ].join('');
      })
      .join('');

    const barsMarkup = points
      .map((pt, idx) => {
        const cx = padLeft + idx * step + step / 2;
        const x = cx - barW / 2;
        const valY = yFor(pt.value);
        const y = Math.min(valY, zeroY);
        const barH = Math.max(2, Math.abs(zeroY - valY));
        const showX = shouldShowAxisTick(idx, points.length, 8);
        return [
          `<rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="${barRx}" fill="#0071e3" opacity="0.94" />`,
          showBarValues
            ? `<text x="${cx}" y="${Math.max(headerH + 16, y - 7)}" text-anchor="middle" font-size="11" font-weight="600" fill="#1d1d1f" font-family='${FONT_MONO}'>${escapeXml(pt.primaryText)}</text>`
            : '',
          showX
            ? `<text x="${cx}" y="${height - padBottom + 22}" text-anchor="middle" font-size="11.5" fill="#515154" font-family='${FONT_SANS}'>${escapeXml(formatXAxisLabel(pt.label, allLabels, points.length > 7 ? 8 : 11))}</text>`
            : '',
        ].join('');
      })
      .join('');

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
      `<rect x="0.5" y="0.5" width="${width - 1}" height="${height - 1}" rx="12" fill="#ffffff" stroke="#e5e5ea" />`,
      headerMarkup,
      gridMarkup,
      barsMarkup,
      `</svg>`,
    ].join('');
    return { svg, width, height };
  }

  // Horizontal bar chart (> 10 points)
  const rowH = 32;
  const padLeft = 144;
  const padRight = 108;
  const padTop = headerH + 16;
  const padBottom = 34;
  const height = padTop + padBottom + points.length * rowH;
  const plotW = width - padLeft - padRight;
  const xFor = (v: number) => padLeft + ((v - domainMin) / span) * plotW;
  const zeroX = xFor(0);

  const gridMarkup = ticks
    .map((tick) => {
      const x = xFor(tick);
      return [
        `<line x1="${x}" y1="${padTop}" x2="${x}" y2="${height - padBottom}" stroke="${tick === 0 ? '#d2d2d7' : '#ececf1'}" stroke-width="1" />`,
        `<text x="${x}" y="${height - 10}" text-anchor="middle" font-size="11" fill="#86868b" font-family='${FONT_MONO}'>${escapeXml(formatAxisTick(tick, useWan))}</text>`,
      ].join('');
    })
    .join('');

  const barsMarkup = points
    .map((pt, idx) => {
      const y = padTop + idx * rowH + 6;
      const barH = 18;
      const valX = xFor(pt.value);
      const x = Math.min(valX, zeroX);
      const barW = Math.max(2, Math.abs(valX - zeroX));
      return [
        `<text x="${padLeft - 12}" y="${y + 13}" text-anchor="end" font-size="12" fill="#515154" font-family='${FONT_SANS}'>${escapeXml(truncateLabel(pt.label, 12))}</text>`,
        `<rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="5" fill="#0071e3" opacity="0.94" />`,
        `<text x="${Math.max(valX, zeroX) + 8}" y="${y + 13}" text-anchor="start" font-size="11.5" fill="#1d1d1f" font-family='${FONT_MONO}'>${escapeXml(pt.primaryText)}</text>`,
      ].join('');
    })
    .join('');

  const svg = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    `<rect x="0.5" y="0.5" width="${width - 1}" height="${height - 1}" rx="12" fill="#ffffff" stroke="#e5e5ea" />`,
    headerMarkup,
    gridMarkup,
    barsMarkup,
    `</svg>`,
  ].join('');
  return { svg, width, height };
}

export async function exportInteractiveChartPng(
  spec: ExportChartSpec,
  filename: string,
  scale = 2,
): Promise<void> {
  const { svg, width, height } = buildExportChartSvg(spec);
  const svgBlob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
  const svgUrl = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('无法渲染导出图表图像'));
      image.src = svgUrl;
    });

    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('浏览器不支持 Canvas 2D 导出');
    }
    ctx.scale(scale, scale);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);

    const pngBlob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error('PNG 编码失败'));
      }, 'image/png');
    });

    const pngUrl = URL.createObjectURL(pngBlob);
    try {
      const link = document.createElement('a');
      link.href = pngUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } finally {
      URL.revokeObjectURL(pngUrl);
    }
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}
