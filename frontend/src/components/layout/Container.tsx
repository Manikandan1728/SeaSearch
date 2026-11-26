import React from 'react';

export interface ContainerProps {
  children: React.ReactNode;
  className?: string;
  size?: 'sm' | 'md' | 'lg' | 'full';
}

export const Container: React.FC<ContainerProps> = ({ children, className = '', size = 'lg' }) => {
  const sizeClasses = {
    sm: 'max-w-3xl',
    md: 'max-w-4xl',
    lg: 'max-w-5xl',
    full: 'max-w-7xl',
  }[size];

  return <div className={`mx-auto w-full px-4 sm:px-6 lg:px-8 ${sizeClasses} ${className}`}>{children}</div>;
};
