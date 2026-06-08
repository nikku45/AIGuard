import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

export const detectText = async (text) => {
  return client.post('/detect-text', { text });
};

export const detectImage = async (file) => {
  const formData = new FormData();
  formData.append('file', file);
  return client.post('/detect-image', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
};

export const detectVideo = async (file) => {
  const formData = new FormData();
  formData.append('file', file);
  return client.post('/detect-video', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
};

export const getHealth = async () => {
  return client.get('/health');
};

export const getMetrics = async () => {
  return client.get('/metrics/summary');
};

export const getRuntimeMetrics = async () => {
  return client.get('/metrics/runtime');
};

export const getHistory = async () => {
  return client.get('/history');
};

export const deleteHistoryRecord = async (id) => {
  return client.delete(`/history/${id}`);
};

export const clearHistory = async () => {
  return client.delete('/history');
};

export default client;
