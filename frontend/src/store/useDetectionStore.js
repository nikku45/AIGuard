import { create } from 'zustand';

const useDetectionStore = create((set) => ({
  result: null,
  isLoading: false,
  error: null,
  history: [],
  
  setResult: (result) => set({ result, isLoading: false, error: null }),
  setLoading: (isLoading) => set({ isLoading }),
  setError: (error) => set({ error, isLoading: false }),
  clearResult: () => set({ result: null }),
  
  addToHistory: (detection) => set((state) => ({ 
    history: [detection, ...state.history].slice(0, 50) 
  })),
  
  setHistory: (history) => set({ history }),
}));

export default useDetectionStore;
