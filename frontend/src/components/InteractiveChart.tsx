import { useEffect, useMemo, useState } from 'react';
import {
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  BarChart3,
  Download,
  ListOrdered,
  PieChart,
  TrendingUp,
} from 'lucide-react';
import type { PlotDataArtifact } from '../types';
import {
  CHART_PIE_PALETTE,
  type ChartType,
  describeDonutSlice,
  exportInteractiveChartPng,
  formatAxisTick,
  formatXAxisLabel,
  pickDefaultChartType,
  shouldShowAxisTick,
  shouldUseHorizontalBar,
  truncateLabel,
} from '../chartExport';
import {
  type CanonicalDecimal,
  compareCanonicalDecimals,
  formatExactNumber,
  formatWanNumber,
  isMonetaryColumn,
  parseCanonicalDecimal,
  parseNumericValue,
} from '../utils';

type SortMode = 'original' | 'desc' | 'asc';

interface InteractiveChartProps {
  plotData: PlotDataArtifact | null;
  loading: boolean;
  pngUrl?: string;
  downloadName?: string;
  displayScale: 'exact' | 'wan';
  question?: string;
  columnLabelMap?: Record<string, string>;
}

interface ChartPoint {
  index: number;
  label: string;
  rawValue: unknown;
  decimal: CanonicalDecimal;
  value: number;
}

export default function InteractiveChart({
  plotData,
  loading,
  pngUrl,
  downloadName,
  displayScale,
  question,
  columnLabelMap,
}: InteractiveChartProps) {
  const [sortMode, setSortMode] = useState<SortMode>('original');
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [userChartType, setUserChartType] = useState<ChartType | null>(null);
  const [exporting, setExporting] = useState(false);

  const parsedPoints = useMemo<ChartPoint[]>(() => {
    if (
      !plotData ||
      typeof plotData !== 'object' ||
      !['bar', 'line', 'pie'].includes(plotData.type) ||
      typeof plotData.x !== 'string' ||
      typeof plotData.y !== 'string' ||
      !Array.isArray(plotData.points)
    ) {
      return [];
    }
    const items: ChartPoint[] = [];
    for (let i = 0; i < plotData.points.length; i += 1) {
      const pt = plotData.points[i];
      if (!pt || typeof pt !== 'object' || Array.isArray(pt)) {
        return [];
      }
      const rawVal = pt[plotData.y];
      const decimal = parseCanonicalDecimal(rawVal);
      const num = parseNumericValue(rawVal);
      if (!decimal || num === null) return [];
      const rawLabel = pt[plotData.x];
      items.push({
        index: i,
        label: rawLabel === null || rawLabel === undefined ? '（空）' : String(rawLabel),
        rawValue: rawVal,
        decimal,
        value: num,
      });
    }
    return items;
  }, [plotData]);

  const canRenderInteractive = parsedPoints.length > 0 && parsedPoints.length <= 1000;
  const showInteractive = canRenderInteractive && Boolean(plotData);

  const positiveSum = useMemo(
    () => parsedPoints.reduce((acc, p) => acc + (p.value > 0 ? p.value : 0), 0),
    [parsedPoints],
  );
  const canPie =
    parsedPoints.length >= 2 &&
    parsedPoints.length <= 12 &&
    parsedPoints.every((p) => p.value >= 0) &&
    positiveSum > 0;
  const canLine = parsedPoints.length >= 2;

  const autoChartType = useMemo(
    () =>
      pickDefaultChartType({
        labels: parsedPoints.map((p) => p.label),
        values: parsedPoints.map((p) => p.value),
        yField: plotData?.y ?? '',
        unit: plotData?.unit,
        plotType: plotData?.type,
        question,
        canPie,
        canLine,
      }),
    [parsedPoints, plotData, question, canPie, canLine],
  );

  useEffect(() => {
    setUserChartType(null);
  }, [plotData]);

  const activeChartType: ChartType = (() => {
    const desired = userChartType ?? autoChartType;
    if (desired === 'pie' && !canPie) return 'bar';
    if (desired === 'line' && !canLine) return 'bar';
    return desired;
  })();

  const sortedPoints = useMemo(() => {
    if (sortMode === 'original') return parsedPoints;
    return [...parsedPoints].sort((a, b) => {
      const cmp = compareCanonicalDecimals(a.decimal, b.decimal);
      if (cmp !== 0) {
        return sortMode === 'desc' ? -cmp : cmp;
      }
      return a.index - b.index;
    });
  }, [parsedPoints, sortMode]);

  const useWan = useMemo(() => {
    if (!plotData || displayScale !== 'wan') return false;
    return isMonetaryColumn(plotData.y, plotData.unit);
  }, [plotData, displayScale]);

  const unitLabel = useMemo(() => {
    if (!plotData) return '';
    if (useWan) {
      return plotData.unit ? `万元 (${plotData.unit})` : '万元';
    }
    return plotData.unit ?? '';
  }, [plotData, useWan]);

  const displayYLabel = plotData ? columnLabelMap?.[plotData.y] ?? plotData.y : '';

  const activePoint =
    hoveredIndex !== null && hoveredIndex >= 0 && hoveredIndex < sortedPoints.length
      ? sortedPoints[hoveredIndex]
      : null;

  const formatPointValue = (pt: ChartPoint): { primary: string; exact: string } => {
    const exact = formatExactNumber(pt.rawValue);
    if (useWan) {
      const wan = formatWanNumber(pt.rawValue);
      if (wan) {
        return { primary: `${wan.display} 万`, exact };
      }
    }
    if (plotData?.unit === '%') {
      return { primary: `${exact}%`, exact: `${exact}%` };
    }
    return {
      primary: plotData?.unit ? `${exact} ${plotData.unit}` : exact,
      exact,
    };
  };

  // Layout geometry for responsive SVG charts
  const useHorizontal =
    activeChartType === 'bar' && shouldUseHorizontalBar(sortedPoints.map((p) => p.label));
  const minVal = sortedPoints.reduce((acc, p) => Math.min(acc, p.value), 0);
  const maxVal = sortedPoints.reduce((acc, p) => Math.max(acc, p.value), 0);
  const domainMin = Math.min(0, minVal);
  const domainMax = maxVal === domainMin ? domainMin + 1 : Math.max(0, maxVal);
  const span = domainMax - domainMin;

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((ratio) => domainMin + span * ratio);

  const handleExportPng = async () => {
    if (!plotData || sortedPoints.length === 0 || exporting) return;
    setExporting(true);
    try {
      const baseName = downloadName
        ? downloadName.replace(/\.png$/i, `_${activeChartType}.png`)
        : `datapilot_${activeChartType}.png`;
      await exportInteractiveChartPng(
        {
          chartType: activeChartType,
          title: displayYLabel || plotData.y,
          unitLabel,
          unit: plotData.unit,
          useWan,
          points: sortedPoints.map((pt) => ({
            label: pt.label,
            value: pt.value,
            primaryText: formatPointValue(pt).primary,
          })),
        },
        baseName,
        2,
      );
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="dp-chart-box">
      <div className="dp-chart-toolbar">
        {showInteractive ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <div className="dp-segmented" role="group" aria-label="图表类型">
              <button
                type="button"
                className={`dp-seg-btn dp-seg-btn-sm ${activeChartType === 'bar' ? 'is-active' : ''}`}
                onClick={() => setUserChartType('bar')}
              >
                <BarChart3 size={13} />
                <span>柱状图</span>
              </button>
              {canLine && (
                <button
                  type="button"
                  className={`dp-seg-btn dp-seg-btn-sm ${activeChartType === 'line' ? 'is-active' : ''}`}
                  onClick={() => setUserChartType('line')}
                >
                  <TrendingUp size={13} />
                  <span>折线图</span>
                </button>
              )}
              {canPie && (
                <button
                  type="button"
                  className={`dp-seg-btn dp-seg-btn-sm ${activeChartType === 'pie' ? 'is-active' : ''}`}
                  onClick={() => setUserChartType('pie')}
                >
                  <PieChart size={13} />
                  <span>饼图</span>
                </button>
              )}
            </div>

            <div className="dp-segmented" role="group" aria-label="图表排序">
              <button
                type="button"
                className={`dp-seg-btn dp-seg-btn-sm ${sortMode === 'original' ? 'is-active' : ''}`}
                onClick={() => setSortMode('original')}
              >
                <ListOrdered size={13} />
                <span>原顺序</span>
              </button>
              <button
                type="button"
                className={`dp-seg-btn dp-seg-btn-sm ${sortMode === 'desc' ? 'is-active' : ''}`}
                onClick={() => setSortMode('desc')}
              >
                <ArrowDownWideNarrow size={13} />
                <span>从高到低</span>
              </button>
              <button
                type="button"
                className={`dp-seg-btn dp-seg-btn-sm ${sortMode === 'asc' ? 'is-active' : ''}`}
                onClick={() => setSortMode('asc')}
              >
                <ArrowUpNarrowWide size={13} />
                <span>从低到高</span>
              </button>
            </div>
          </div>
        ) : (
          <span style={{ fontSize: 12.5, color: 'var(--dp-muted)' }}>
            {loading ? '正在加载交互绘图数据…' : '图表预览视图'}
          </span>
        )}

        {showInteractive ? (
          <button
            type="button"
            className="dp-artifact-link"
            disabled={exporting}
            onClick={() => {
              void handleExportPng();
            }}
          >
            <Download size={14} />
            <span>{exporting ? '正在导出…' : '导出高清 PNG'}</span>
          </button>
        ) : (
          pngUrl && (
            <a className="dp-artifact-link" href={pngUrl} download={downloadName}>
              <Download size={14} />
              <span>下载 PNG 图表</span>
            </a>
          )
        )}
      </div>

      {showInteractive && plotData ? (
        <div className="dp-svg-chart-card">
          <div className="dp-svg-chart-head">
            <span className="dp-svg-chart-title">
              {displayYLabel}
              {unitLabel ? `（${unitLabel}）` : ''}
            </span>
            <span className="dp-svg-chart-hover-readout">
              {activePoint ? (
                <>
                  <strong>{activePoint.label}</strong>：
                  <span className="dp-mono-val">{formatPointValue(activePoint).primary}</span>
                  {activeChartType === 'pie' && positiveSum > 0 && plotData.unit !== '%' && (
                    <span className="dp-muted-exact">
                      （占 {((activePoint.value / positiveSum) * 100).toFixed(1)}%）
                    </span>
                  )}
                  {useWan && (
                    <span className="dp-muted-exact">
                      （精确原值 {formatPointValue(activePoint).exact}
                      {plotData.unit ? ` ${plotData.unit}` : ''}）
                    </span>
                  )}
                </>
              ) : (
                <span>
                  {activeChartType === 'pie'
                    ? '悬停扇区查看精确已验核数值'
                    : activeChartType === 'line'
                      ? '悬停数据点查看精确已验核数值'
                      : '悬停柱体查看精确已验核数值'}
                </span>
              )}
            </span>
          </div>

          {activeChartType === 'pie' ? (
            (() => {
              const cx = 136;
              const cy = 136;
              const outerR = 104;
              const innerR = 58;
              let cursor = -Math.PI / 2;
              const slices = sortedPoints.map((pt, idx) => {
                const ratio = positiveSum > 0 ? pt.value / positiveSum : 0;
                const startAngle = cursor;
                const endAngle = cursor + ratio * Math.PI * 2;
                cursor = endAngle;
                return {
                  pt,
                  idx,
                  ratio,
                  startAngle,
                  endAngle,
                  color: CHART_PIE_PALETTE[idx % CHART_PIE_PALETTE.length],
                };
              });
              const focused = activePoint
                ? slices.find((s) => s.idx === hoveredIndex) ?? null
                : slices[0] ?? null;

              return (
                <div className="dp-pie-layout">
                  <svg
                    className="dp-pie-svg"
                    viewBox="0 0 272 272"
                    role="img"
                    aria-label={`${displayYLabel} 交互环形饼图`}
                  >
                    {slices.map((s) => {
                      const isHovered = hoveredIndex === s.idx;
                      const d = describeDonutSlice(
                        cx,
                        cy,
                        isHovered ? outerR + 6 : outerR,
                        innerR,
                        s.startAngle,
                        s.endAngle,
                      );
                      return (
                        <path
                          key={`${s.pt.index}-${s.pt.label}`}
                          d={d}
                          fill={s.color}
                          stroke="#ffffff"
                          strokeWidth={2}
                          opacity={hoveredIndex !== null && !isHovered ? 0.55 : 0.96}
                          style={{ cursor: 'pointer', transition: 'opacity 140ms ease' }}
                          tabIndex={0}
                          onMouseEnter={() => setHoveredIndex(s.idx)}
                          onMouseLeave={() => setHoveredIndex((cur) => (cur === s.idx ? null : cur))}
                          onFocus={() => setHoveredIndex(s.idx)}
                          onBlur={() => setHoveredIndex((cur) => (cur === s.idx ? null : cur))}
                        />
                      );
                    })}
                    {focused && (
                      <g pointerEvents="none">
                        <text
                          x={cx}
                          y={cy - 6}
                          textAnchor="middle"
                          fontSize="12.5"
                          fill="#6e6e73"
                          fontWeight="500"
                        >
                          {truncateLabel(focused.pt.label, 8)}
                        </text>
                        <text
                          x={cx}
                          y={cy + 16}
                          textAnchor="middle"
                          fontSize="15"
                          fill="#1d1d1f"
                          fontWeight="700"
                          fontFamily="var(--dp-mono)"
                        >
                          {plotData.unit === '%'
                            ? `${formatExactNumber(focused.pt.rawValue)}%`
                            : `${(focused.ratio * 100).toFixed(1)}%`}
                        </text>
                      </g>
                    )}
                  </svg>

                  <div className="dp-pie-legend" role="list">
                    {slices.map((s) => {
                      const isHovered = hoveredIndex === s.idx;
                      const { primary } = formatPointValue(s.pt);
                      const pctText = `${(s.ratio * 100).toFixed(1)}%`;
                      return (
                        <button
                          key={`${s.pt.index}-${s.pt.label}`}
                          type="button"
                          className={`dp-pie-legend-item ${isHovered ? 'is-active' : ''}`}
                          onMouseEnter={() => setHoveredIndex(s.idx)}
                          onMouseLeave={() => setHoveredIndex((cur) => (cur === s.idx ? null : cur))}
                          onFocus={() => setHoveredIndex(s.idx)}
                          onBlur={() => setHoveredIndex((cur) => (cur === s.idx ? null : cur))}
                        >
                          <span className="dp-pie-legend-left">
                            <span className="dp-pie-dot" style={{ background: s.color }} />
                            <span className="dp-pie-label">{s.pt.label}</span>
                          </span>
                          <span className="dp-pie-val">
                            <span>{primary}</span>
                            {plotData.unit !== '%' && <span className="dp-pie-pct">{pctText}</span>}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })()
          ) : activeChartType === 'line' ? (
            (() => {
              const width = 680;
              const height = 290;
              const padLeft = 66;
              const padRight = 24;
              const padTop = 22;
              const padBottom = 52;
              const plotW = width - padLeft - padRight;
              const plotH = height - padTop - padBottom;
              const yFor = (v: number) => padTop + ((domainMax - v) / span) * plotH;
              const zeroY = yFor(0);
              const xForIdx = (idx: number) =>
                sortedPoints.length === 1
                  ? padLeft + plotW / 2
                  : padLeft + (idx / (sortedPoints.length - 1)) * plotW;

              const coords = sortedPoints.map((pt, idx) => ({
                pt,
                idx,
                cx: xForIdx(idx),
                cy: yFor(pt.value),
              }));
              const linePath = coords
                .map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.cx} ${c.cy}`)
                .join(' ');
              const areaPath =
                coords.length > 0
                  ? `${linePath} L ${coords[coords.length - 1].cx} ${zeroY} L ${coords[0].cx} ${zeroY} Z`
                  : '';
              const gradId = `dp-area-${plotData.y.replace(/[^a-zA-Z0-9]/g, '') || 'v'}`;
              const allLabels = sortedPoints.map((p) => p.label);
              const isDense = sortedPoints.length > 40;
              const hitW =
                sortedPoints.length <= 1
                  ? plotW
                  : Math.max(4, plotW / (sortedPoints.length - 1));

              return (
                <svg
                  className="dp-svg-chart"
                  viewBox={`0 0 ${width} ${height}`}
                  role="img"
                  aria-label={`${displayYLabel} 交互折线图`}
                >
                  <defs>
                    <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#0071e3" stopOpacity="0.22" />
                      <stop offset="100%" stopColor="#0071e3" stopOpacity="0.01" />
                    </linearGradient>
                  </defs>
                  {ticks.map((tick, idx) => {
                    const y = yFor(tick);
                    return (
                      <g key={idx}>
                        <line
                          x1={padLeft}
                          y1={y}
                          x2={width - padRight}
                          y2={y}
                          stroke={tick === 0 ? '#d2d2d7' : '#ececf1'}
                          strokeWidth={tick === 0 ? 1.2 : 1}
                        />
                        <text
                          x={padLeft - 8}
                          y={y + 4}
                          textAnchor="end"
                          fontSize="11"
                          fill="#86868b"
                          fontFamily="var(--dp-mono)"
                        >
                          {formatAxisTick(tick, useWan)}
                        </text>
                      </g>
                    );
                  })}

                  {areaPath && <path d={areaPath} fill={`url(#${gradId})`} />}
                  <path
                    d={linePath}
                    fill="none"
                    stroke="#0071e3"
                    strokeWidth={isDense ? 2 : 2.5}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />

                  {coords.map(({ pt, idx, cx, cy }) => {
                    const isHovered = hoveredIndex === idx;
                    const { primary } = formatPointValue(pt);
                    const showXLabel = shouldShowAxisTick(idx, sortedPoints.length, 8);
                    const labelX = Math.min(width - padRight - 36, Math.max(padLeft + 36, cx));
                    return (
                      <g
                        key={`${pt.index}-${pt.label}`}
                        className="dp-bar-group"
                        tabIndex={isDense ? -1 : 0}
                        onMouseEnter={() => setHoveredIndex(idx)}
                        onMouseLeave={() => setHoveredIndex((cur) => (cur === idx ? null : cur))}
                        onFocus={() => setHoveredIndex(idx)}
                        onBlur={() => setHoveredIndex((cur) => (cur === idx ? null : cur))}
                      >
                        <rect
                          x={cx - hitW / 2}
                          y={padTop}
                          width={hitW}
                          height={plotH}
                          fill="transparent"
                        />
                        {isHovered && (
                          <line
                            x1={cx}
                            y1={padTop}
                            x2={cx}
                            y2={height - padBottom}
                            stroke="#0071e3"
                            strokeDasharray="3 3"
                            strokeOpacity={0.45}
                          />
                        )}
                        {(!isDense || isHovered) && (
                          <circle
                            cx={cx}
                            cy={cy}
                            r={isHovered ? 5.5 : 4}
                            fill={isHovered ? '#005bb5' : '#ffffff'}
                            stroke="#0071e3"
                            strokeWidth={2.2}
                          />
                        )}
                        {isHovered && (
                          <text
                            x={labelX}
                            y={Math.max(14, cy - 10)}
                            textAnchor="middle"
                            fontSize="11"
                            fontWeight="600"
                            fill="#1d1d1f"
                            fontFamily="var(--dp-mono)"
                          >
                            {primary}
                          </text>
                        )}
                        {showXLabel && (
                          <text
                            x={cx}
                            y={height - padBottom + 18}
                            textAnchor="middle"
                            fontSize="11"
                            fill={isHovered ? '#1d1d1f' : '#515154'}
                            fontWeight={isHovered ? '600' : '400'}
                          >
                            {formatXAxisLabel(pt.label, allLabels, sortedPoints.length > 7 ? 8 : 10)}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>
              );
            })()
          ) : !useHorizontal ? (
            (() => {
              const width = 680;
              const height = 290;
              const padLeft = 66;
              const padRight = 20;
              const padTop = 18;
              const padBottom = 52;
              const plotW = width - padLeft - padRight;
              const plotH = height - padTop - padBottom;
              const yFor = (v: number) => padTop + ((domainMax - v) / span) * plotH;
              const zeroY = yFor(0);
              const step = plotW / sortedPoints.length;
              const isDense = sortedPoints.length > 40;
              const barW = Math.min(48, Math.max(2, step * (isDense ? 0.74 : 0.56)));
              const barRx = barW >= 8 ? 6 : barW >= 4 ? 2 : 1;
              const allLabels = sortedPoints.map((p) => p.label);

              return (
                <svg
                  className="dp-svg-chart"
                  viewBox={`0 0 ${width} ${height}`}
                  role="img"
                  aria-label={`${displayYLabel} 交互柱状图`}
                >
                  {ticks.map((tick, idx) => {
                    const y = yFor(tick);
                    return (
                      <g key={idx}>
                        <line
                          x1={padLeft}
                          y1={y}
                          x2={width - padRight}
                          y2={y}
                          stroke={tick === 0 ? '#d2d2d7' : '#ececf1'}
                          strokeWidth={tick === 0 ? 1.2 : 1}
                        />
                        <text
                          x={padLeft - 8}
                          y={y + 4}
                          textAnchor="end"
                          fontSize="11"
                          fill="#86868b"
                          fontFamily="var(--dp-mono)"
                        >
                          {formatAxisTick(tick, useWan)}
                        </text>
                      </g>
                    );
                  })}

                  {sortedPoints.map((pt, idx) => {
                    const cx = padLeft + idx * step + step / 2;
                    const x = cx - barW / 2;
                    const valY = yFor(pt.value);
                    const y = Math.min(valY, zeroY);
                    const barH = Math.max(2, Math.abs(zeroY - valY));
                    const isHovered = hoveredIndex === idx;
                    const { primary } = formatPointValue(pt);
                    const showXLabel = shouldShowAxisTick(idx, sortedPoints.length, 8);
                    const labelX = Math.min(width - padRight - 36, Math.max(padLeft + 36, cx));
                    return (
                      <g
                        key={`${pt.index}-${pt.label}`}
                        className="dp-bar-group"
                        tabIndex={isDense ? -1 : 0}
                        onMouseEnter={() => setHoveredIndex(idx)}
                        onMouseLeave={() => setHoveredIndex((cur) => (cur === idx ? null : cur))}
                        onFocus={() => setHoveredIndex(idx)}
                        onBlur={() => setHoveredIndex((cur) => (cur === idx ? null : cur))}
                      >
                        <rect
                          x={padLeft + idx * step}
                          y={padTop}
                          width={step}
                          height={plotH}
                          fill="transparent"
                        />
                        <rect
                          x={x}
                          y={y}
                          width={barW}
                          height={barH}
                          rx={barRx}
                          fill={isHovered ? '#005bb5' : '#0071e3'}
                          opacity={hoveredIndex !== null && !isHovered ? 0.55 : 0.94}
                        />
                        {isHovered && (
                          <text
                            x={labelX}
                            y={Math.max(12, y - 6)}
                            textAnchor="middle"
                            fontSize="11"
                            fontWeight="600"
                            fill="#1d1d1f"
                            fontFamily="var(--dp-mono)"
                          >
                            {primary}
                          </text>
                        )}
                        {showXLabel && (
                          <text
                            x={cx}
                            y={height - padBottom + 18}
                            textAnchor="middle"
                            fontSize="11"
                            fill={isHovered ? '#1d1d1f' : '#515154'}
                            fontWeight={isHovered ? '600' : '400'}
                          >
                            {formatXAxisLabel(pt.label, allLabels, sortedPoints.length > 7 ? 8 : 10)}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>
              );
            })()
          ) : (
            (() => {
              const rowH = 30;
              const width = 680;
              const padLeft = 124;
              const padRight = 92;
              const padTop = 12;
              const padBottom = 28;
              const height = padTop + padBottom + sortedPoints.length * rowH;
              const plotW = width - padLeft - padRight;
              const xFor = (v: number) => padLeft + ((v - domainMin) / span) * plotW;
              const zeroX = xFor(0);

              return (
                <svg
                  className="dp-svg-chart"
                  viewBox={`0 0 ${width} ${height}`}
                  role="img"
                  aria-label={`${displayYLabel} 横向交互柱状图`}
                >
                  {ticks.map((tick, idx) => {
                    const x = xFor(tick);
                    return (
                      <g key={idx}>
                        <line
                          x1={x}
                          y1={padTop}
                          x2={x}
                          y2={height - padBottom}
                          stroke={tick === 0 ? '#d2d2d7' : '#ececf1'}
                          strokeWidth={1}
                        />
                        <text
                          x={x}
                          y={height - 8}
                          textAnchor="middle"
                          fontSize="10.5"
                          fill="#86868b"
                          fontFamily="var(--dp-mono)"
                        >
                          {formatAxisTick(tick, useWan)}
                        </text>
                      </g>
                    );
                  })}

                  {sortedPoints.map((pt, idx) => {
                    const y = padTop + idx * rowH + 5;
                    const barH = 18;
                    const valX = xFor(pt.value);
                    const x = Math.min(valX, zeroX);
                    const barW = Math.max(2, Math.abs(valX - zeroX));
                    const isHovered = hoveredIndex === idx;
                    const { primary } = formatPointValue(pt);
                    return (
                      <g
                        key={`${pt.index}-${pt.label}`}
                        className="dp-bar-group"
                        tabIndex={0}
                        onMouseEnter={() => setHoveredIndex(idx)}
                        onMouseLeave={() => setHoveredIndex((cur) => (cur === idx ? null : cur))}
                        onFocus={() => setHoveredIndex(idx)}
                        onBlur={() => setHoveredIndex((cur) => (cur === idx ? null : cur))}
                      >
                        <rect
                          x={0}
                          y={padTop + idx * rowH}
                          width={width}
                          height={rowH}
                          fill={isHovered ? 'rgba(0,113,227,0.05)' : 'transparent'}
                        />
                        <text
                          x={padLeft - 10}
                          y={y + 13}
                          textAnchor="end"
                          fontSize="11.5"
                          fill={isHovered ? '#1d1d1f' : '#515154'}
                          fontWeight={isHovered ? '600' : '400'}
                        >
                          {truncateLabel(pt.label, 12)}
                        </text>
                        <rect
                          x={x}
                          y={y}
                          width={barW}
                          height={barH}
                          rx={5}
                          fill={isHovered ? '#005bb5' : '#0071e3'}
                          opacity={hoveredIndex !== null && !isHovered ? 0.55 : 0.94}
                        />
                        <text
                          x={Math.max(valX, zeroX) + 6}
                          y={y + 13}
                          textAnchor="start"
                          fontSize="11"
                          fill={isHovered ? '#1d1d1f' : '#6e6e73'}
                          fontFamily="var(--dp-mono)"
                        >
                          {primary}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              );
            })()
          )}
        </div>
      ) : (
        <img className="dp-chart-img" src={pngUrl} alt="已验核分析图表" />
      )}
    </div>
  );
}
