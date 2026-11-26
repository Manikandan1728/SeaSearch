import React from 'react';

export interface BadgeProps {
  children: React.ReactNode;
  variant?: 'brand' | 'slate' | 'green' | 'amber' | 'purple';
  size?: 'sm' | 'md';
  className?: string;
}

export const Badge: React.FC<BadgeProps> = ({
  children,
  variant = 'slate',
  size = 'md',
  className = '',
}) => {
  const sizeClasses = {
    sm: 'px-1.5 py-0.5 text-xs',
    md: 'px-2.5 py-0.5 text-xs font-medium',
  }[size];

  const variantClasses = {
    brand: 'bg-primary-tint text-primary border border-rose-200',
    slate: 'bg-surface-subtle text-text-secondary border border-border',
    green: 'bg-success-tint text-success border border-teal-200',
    amber: 'bg-amber-50 text-amber-700 border border-amber-200',
    purple: 'bg-primary-tint text-primary border border-rose-200',
  }[variant];

  return (
    <span className={`inline-flex items-center rounded-full ${sizeClasses} ${variantClasses} ${className}`}>
      {children}
    </span>
  );
};
