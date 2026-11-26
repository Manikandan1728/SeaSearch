/**
 * SeaSearch 404 Not Found Page.
 * Styled with Rose + Warm White theme.
 */

import React from 'react';
import { Button } from '../components/ui/Button';
import { AlertCircle } from 'lucide-react';

interface NotFoundPageProps {
  onNavigate: (to: string) => void;
}

export const NotFoundPage: React.FC<NotFoundPageProps> = ({ onNavigate }) => {
  return (
    <div className="min-h-screen flex flex-col items-center justify-center bg-background text-text-main px-4 text-center font-sans">
      <div className="w-12 h-12 rounded-xl bg-surface-subtle border border-border flex items-center justify-center text-text-muted mb-4">
        <AlertCircle className="w-6 h-6" />
      </div>
      <h1 className="text-3xl font-extrabold text-text-main tracking-tight">404</h1>
      <p className="text-sm text-text-muted mt-1 max-w-xs">
        The requested page does not exist.
      </p>

      <div className="mt-6">
        <Button
          variant="primary"
          size="sm"
          onClick={() => onNavigate('/')}
        >
          Return Home
        </Button>
      </div>
    </div>
  );
};
