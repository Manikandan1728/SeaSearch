import React from 'react';
import { Search } from 'lucide-react';
import { Container } from './Container';
import { Badge } from '../ui/Badge';

export const Header: React.FC = () => {
  return (
    <header className="border-b border-border bg-surface sticky top-0 z-40">
      <Container size="lg">
        <div className="flex h-16 items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary text-white shadow-xs">
              <Search className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-lg font-bold tracking-tight text-text-main">SeaSearch</span>
                <Badge variant="brand" size="sm">v0.1.0</Badge>
              </div>
              <p className="text-xs text-text-muted hidden sm:block">Telegram Knowledge Discovery & Retrieval</p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1.5 text-xs font-medium text-success bg-success-tint px-2.5 py-1 rounded-full border border-teal-200">
              <span className="h-2 w-2 rounded-full bg-success animate-pulse"></span>
              <span>Backend Ready</span>
            </div>
          </div>
        </div>
      </Container>
    </header>
  );
};
