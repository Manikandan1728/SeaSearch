/**
 * SeaSearch Main Application Entry Component.
 * Wraps the application with AuthProvider and mounts the AppRouter.
 */

import React from 'react';
import { AuthProvider } from '../features/auth/context/AuthContext';
import { AppRouter } from '../routes/Router';

export const App: React.FC = () => {
  return (
    <AuthProvider>
      <AppRouter />
    </AuthProvider>
  );
};
