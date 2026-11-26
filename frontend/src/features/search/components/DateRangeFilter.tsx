/**
 * frontend/src/features/search/components/DateRangeFilter.tsx
 * Styled with Rose + Warm White theme.
 */

import React, { useState } from 'react';
import { Calendar, X } from 'lucide-react';
import { DateRangeState } from '../hooks/useTenantSearch';

export interface DateRangeFilterProps {
  value: DateRangeState;
  onChange: (range: DateRangeState) => void;
  disabled?: boolean;
}

export const DateRangeFilter: React.FC<DateRangeFilterProps> = ({
  value,
  onChange,
  disabled = false,
}) => {
  const [isCustomOpen, setIsCustomOpen] = useState<boolean>(value.preset === 'custom');

  const handlePresetChange = (preset: 'any' | '7d' | '30d' | 'custom') => {
    const now = new Date();
    if (preset === 'any') {
      setIsCustomOpen(false);
      onChange({ preset: 'any', startDate: null, endDate: null });
    } else if (preset === '7d') {
      setIsCustomOpen(false);
      const start = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000);
      onChange({
        preset: '7d',
        startDate: start.toISOString(),
        endDate: now.toISOString(),
      });
    } else if (preset === '30d') {
      setIsCustomOpen(false);
      const start = new Date(now.getTime() - 30 * 24 * 60 * 60 * 1000);
      onChange({
        preset: '30d',
        startDate: start.toISOString(),
        endDate: now.toISOString(),
      });
    } else if (preset === 'custom') {
      setIsCustomOpen(true);
      onChange({
        preset: 'custom',
        startDate: value.startDate,
        endDate: value.endDate,
      });
    }
  };

  const handleCustomStart = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value ? new Date(e.target.value).toISOString() : null;
    onChange({ ...value, preset: 'custom', startDate: val });
  };

  const handleCustomEnd = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value ? new Date(e.target.value).toISOString() : null;
    onChange({ ...value, preset: 'custom', endDate: val });
  };

  const handleClear = () => {
    setIsCustomOpen(false);
    onChange({ preset: 'any', startDate: null, endDate: null });
  };

  return (
    <div className="flex flex-wrap items-center gap-2">
      <div className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-surface border border-border-strong rounded-xl text-xs text-text-main shadow-xs">
        <Calendar className="w-3.5 h-3.5 text-primary shrink-0" />
        <select
          value={value.preset}
          onChange={(e) => handlePresetChange(e.target.value as any)}
          disabled={disabled}
          className="bg-transparent text-text-main text-xs font-medium focus:outline-none cursor-pointer pr-2 disabled:opacity-50"
        >
          <option value="any" className="bg-surface text-text-main">Any Time</option>
          <option value="7d" className="bg-surface text-text-main">Last 7 Days</option>
          <option value="30d" className="bg-surface text-text-main">Last 30 Days</option>
          <option value="custom" className="bg-surface text-text-main">Custom Date Range...</option>
        </select>

        {value.preset !== 'any' && (
          <button
            type="button"
            onClick={handleClear}
            disabled={disabled}
            className="p-0.5 text-text-muted hover:text-text-main rounded"
            title="Clear date filter"
          >
            <X className="w-3 h-3" />
          </button>
        )}
      </div>

      {isCustomOpen && (
        <div className="flex items-center gap-2 bg-surface-subtle border border-border px-2.5 py-1 rounded-xl text-xs">
          <label htmlFor="custom-start-date" className="text-text-muted text-[11px]">From:</label>
          <input
            id="custom-start-date"
            type="date"
            onChange={handleCustomStart}
            disabled={disabled}
            className="bg-surface border border-border rounded px-2 py-0.5 text-xs text-text-main focus:outline-none focus:ring-1 focus:ring-primary"
          />
          <label htmlFor="custom-end-date" className="text-text-muted text-[11px]">To:</label>
          <input
            id="custom-end-date"
            type="date"
            onChange={handleCustomEnd}
            disabled={disabled}
            className="bg-surface border border-border rounded px-2 py-0.5 text-xs text-text-main focus:outline-none focus:ring-1 focus:ring-primary"
          />
        </div>
      )}
    </div>
  );
};
