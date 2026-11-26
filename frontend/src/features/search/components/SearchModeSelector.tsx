/**
 * frontend/src/features/search/components/SearchModeSelector.tsx
 * Styled with Rose + Warm White theme tokens:
 * Selected mode: bg-primary-tint (#FFF1F2) and text-primary (#E11D48)
 * Unselected mode: neutral background and text.
 */

import React from 'react';
import { Sparkles, Brain, Type } from 'lucide-react';
import { SearchModeOption } from '../hooks/useTenantSearch';

export interface SearchModeSelectorProps {
  selectedMode: SearchModeOption;
  onChange: (mode: SearchModeOption) => void;
  disabled?: boolean;
}

interface ModeDef {
  id: SearchModeOption;
  label: string;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
}

const MODES: ModeDef[] = [
  {
    id: 'hybrid',
    label: 'Hybrid',
    description: 'Combines vector semantics & SQLite FTS5 keyword matching via RRF',
    icon: Sparkles,
  },
  {
    id: 'semantic',
    label: 'Semantic',
    description: 'Finds messages with conceptually related meaning using dense embeddings',
    icon: Brain,
  },
  {
    id: 'lexical',
    label: 'Keyword',
    description: 'Finds exact keyword matches and phrase expressions via BM25',
    icon: Type,
  },
];

export const SearchModeSelector: React.FC<SearchModeSelectorProps> = ({
  selectedMode,
  onChange,
  disabled = false,
}) => {
  return (
    <div
      role="radiogroup"
      aria-label="Retrieval Mode"
      className="inline-flex p-1 bg-surface-subtle border border-border rounded-xl gap-1 shadow-xs"
    >
      {MODES.map((mode) => {
        const isSelected = selectedMode === mode.id;
        const Icon = mode.icon;

        return (
          <button
            key={mode.id}
            type="button"
            role="radio"
            aria-checked={isSelected}
            disabled={disabled}
            onClick={() => onChange(mode.id)}
            title={mode.description}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
              isSelected
                ? 'bg-primary-tint text-primary border border-rose-200 shadow-xs font-semibold'
                : 'text-text-secondary hover:text-text-main hover:bg-surface'
            } disabled:opacity-50 disabled:cursor-not-allowed`}
          >
            <Icon className={`w-3.5 h-3.5 ${isSelected ? 'text-primary' : 'text-text-muted'}`} />
            <span>{mode.label}</span>
          </button>
        );
      })}
    </div>
  );
};
