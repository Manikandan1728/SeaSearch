import React from 'react';
import { ListFilter } from 'lucide-react';

export interface ResultCountSelectorProps {
  currentLimit: number;
  onSelectLimit: (limit: number) => void;
  disabled?: boolean;
}

export const ResultCountSelector: React.FC<ResultCountSelectorProps> = ({
  currentLimit,
  onSelectLimit,
  disabled = false,
}) => {
  const options = [10, 20, 50];

  return (
    <div className="flex items-center gap-2">
      <label htmlFor="result-count-select" className="text-xs font-semibold text-text-muted uppercase tracking-wider flex items-center gap-1.5">
        <ListFilter className="h-3.5 w-3.5 text-text-muted" />
        <span>Results:</span>
      </label>
      <select
        id="result-count-select"
        value={currentLimit}
        onChange={(e) => onSelectLimit(Number(e.target.value))}
        disabled={disabled}
        aria-label="Number of results to display"
        className="text-xs rounded-lg border border-border-strong bg-surface px-2.5 py-1.5 font-medium text-text-main shadow-xs focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary disabled:opacity-50"
      >
        {options.map((opt) => (
          <option key={opt} value={opt}>
            {opt} items
          </option>
        ))}
      </select>
    </div>
  );
};
