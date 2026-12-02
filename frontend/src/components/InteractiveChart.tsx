import { useMemo, useState } from 'react';
import { ArrowDownWideNarrow, ArrowUpNarrowWide, Download, Image, ListOrdered } from 'lucide-react';
import type { PlotDataArtifact } from '../types';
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
type ChartViewMode = 'interactive' | 'png';

interface InteractiveChartProps {
  plotData: PlotDataArtifact | null;
  loading: boolean;
  pngUrl: string;
  downloadName: string;
  displayScale: 'exact' | 'wan';
}

interface ChartPoint {
  index: number;
  label: string;
  rawValue: unknown;
  decimal: CanonicalDecimal;
  value: number;
}

function formatAxisTick(value: number, useWan: boolean): string {
  const scaled = useWan ? value / 10000 : value;
  const abs = Math.abs(scaled);
  if (abs === 0) return '0';
  if (abs >= 1e8) return `${(scaled / 1e8).toFixed(1)}亿`;
  if (!useWan && abs >= 1e4) return `${(scaled / 1e4).toFixed(1)}万`;
  if (abs >= 100) return Math.round(scaled).toLocaleString('en-US');
  return Number(scaled.toFixed(2)).toString();
}

function truncateLabel(text: string, maxLen: number): string {
  return text.length > maxLen ? `${text.slice(0, maxLen - 1)}…` : text;
}

export default function InteractiveChart({
  plotData,
  loading,
  pngUrl,
  downloadName,
  displayScale,
}: InteractiveChartProps) {
  const [sortMode, setSortMode] = useState<SortMode>('original');
  const [viewMode, setViewMode] = useState<ChartViewMode>('interactive');
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  const parsedPoints = useMemo<ChartPoint[]>(() => {
    if (
      !plotData ||
      typeof plotData !== 'object' ||
      plotData.type !== 'bar' ||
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

  const canRenderInteractive = parsedPoints.length > 0 && parsedPoints.length <= 40;
  const effectiveView: ChartViewMode = canRenderInteractive ? viewMode : 'png';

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
    return {
      primary: plotData?.unit ? `${exact} ${plotData.unit}` : exact,
      exact,
    };
  };

  // Layout geometry for responsive SVG bar chart
  const useHorizontal = sortedPoints.length > 10;
  const minVal = sortedPoints.reduce((acc, p) => Math.min(acc, p.value), 0);
  const maxVal = sortedPoints.reduce((acc, p) => Math.max(acc, p.value), 0);
  const domainMin = Math.min(0, minVal);
  const domainMax = maxVal === domainMin ? domainMin + 1 : Math.max(0, maxVal);
  const span = domainMax - domainMin;

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((ratio) => domainMin + span * ratio);

  return (
    <div className="dp-chart-box">
      <div className="dp-chart-toolbar">
        {canRenderInteractive ? (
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
        ) : (
          <span style={{ fontSize: 12.5, color: 'var(--dp-muted)' }}>
            {loading ? '正在加载交互绘图数据…' : '审计 PNG 视图'}
          </span>
        )}

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {canRenderInteractive && (
            <div className="dp-segmented" role="group" aria-label="图表模式">
              <button
                type="button"
                className={`dp-seg-btn dp-seg-btn-sm ${effectiveView === 'interactive' ? 'is-active' : ''}`}
                onClick={() => setViewMode('interactive')}
              >
                交互图表
              </button>
              <button
                type="button"
                className={`dp-seg-btn dp-seg-btn-sm ${effectiveView === 'png' ? 'is-active' : ''}`}
                onClick={() => setViewMode('png')}
              >
                <Image size={12} />
                <span>审计 PNG</span>
              </button>
            </div>
          )}

          <a className="dp-artifact-link" href={pngUrl} download={downloadName}>
            <Download size={14} />
            <span>下载 PNG 图表</span>
          </a>
        </div>
      </div>

      {effectiveView === 'interactive' && plotData ? (
        <div className="dp-svg-chart-card">
          <div className="dp-svg-chart-head">
            <span className="dp-svg-chart-title">
              {plotData.y}
              {unitLabel ? `（${unitLabel}）` : ''}
            </span>
            <span className="dp-svg-chart-hover-readout">
              {activePoint ? (
                <>
                  <strong>{activePoint.label}</strong>：
                  <span className="dp-mono-val">{formatPointValue(activePoint).primary}</span>
                  {useWan && (
                    <span className="dp-muted-exact">
                      （精确原值 {formatPointValue(activePoint).exact}
                      {plotData.unit ? ` ${plotData.unit}` : ''}）
                    </span>
                  )}
                </>
              ) : (
                <span>悬停柱体查看精确已验核数值</span>
              )}
            </span>
          </div>

          {!useHorizontal ? (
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
              const barW = Math.min(48, Math.max(16, step * 0.56));

              return (
                <svg
                  className="dp-svg-chart"
                  viewBox={`0 0 ${width} ${height}`}
                  role="img"
                  aria-label={`${plotData.y} 交互柱状图`}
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
                          rx={6}
                          fill={isHovered ? '#005bb5' : '#0071e3'}
                          opacity={hoveredIndex !== null && !isHovered ? 0.55 : 0.94}
                        />
                        {isHovered && (
                          <text
                            x={cx}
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
                        <text
                          x={cx}
                          y={height - padBottom + 18}
                          textAnchor="middle"
                          fontSize="11.5"
                          fill={isHovered ? '#1d1d1f' : '#515154'}
                          fontWeight={isHovered ? '600' : '400'}
                        >
                          {truncateLabel(pt.label, sortedPoints.length > 7 ? 7 : 10)}
                        </text>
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
                  aria-label={`${plotData.y} 横向交互柱状图`}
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
