import React from 'react';
import { AlertCircle, RefreshCw } from 'lucide-react';
import { Button } from '../../../components/ui/Button';

export interface SearchErrorProps {
  message: string;
  onRetry?: () => void;
}

export const SearchError: React.FC<SearchErrorProps> = ({ message, onRetry }) => {
  return (
    <div
      role="alert"
      className="p-5 rounded-xl border border-rose-200 bg-rose-50 text-text-main my-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 shadow-xs"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="h-5 w-5 text-error mt-0.5 flex-shrink-0" />
        <div>
          <h4 className="font-semibold text-sm text-error">Search Error</h4>
          <p className="text-xs text-text-secondary mt-0.5">{message}</p>
        </div>
      </div>

      {onRetry && (
        <Button
          variant="outline"
          size="sm"
          onClick={onRetry}
          className="bg-surface border-rose-300 text-error hover:bg-rose-100 flex-shrink-0"
        >
          <RefreshCw className="h-3.5 w-3.5 mr-1.5" />
          <span>Retry</span>
        </Button>
      )}
    </div>
  );
};
