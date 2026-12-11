import type { AiwApi } from '../shared/types';


declare global {
  interface Window {
    aiw: AiwApi;
  }
}
