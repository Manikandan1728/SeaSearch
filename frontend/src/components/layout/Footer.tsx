import React from 'react';
import { Container } from './Container';

export const Footer: React.FC = () => {
  return (
    <footer className="border-t border-border bg-surface py-6 mt-auto">
      <Container size="lg">
        <div className="flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-text-muted">
          <div>
            <span>SeaSearch &bull; Hybrid Information Retrieval Engine</span>
          </div>
          <div className="flex items-center gap-4">
            <span>SQLite FTS5 + BGE-M3 (ChromaDB) + RRF</span>
            <span className="text-border-strong">|</span>
            <span>10,000 Indexed Messages</span>
          </div>
        </div>
      </Container>
    </footer>
  );
};
