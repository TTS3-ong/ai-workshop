import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron';
import type { AiwApi, DatasetEvent, InstallEvent, LauncherState, PhoneAccessState, PhoneChange, UpdateState } from '../shared/types';

const invoke = (name: string, ...args: unknown[]) => ipcRenderer.invoke(`aiw:${name}`, ...args);

function listen<T>(channel: string, cb: (payload: T) => void): () => void {
  const handler = (_e: IpcRendererEvent, payload: T) => cb(payload);
  ipcRenderer.on(channel, handler);
  return () => ipcRenderer.removeListener(channel, handler);
}

const api: AiwApi = {
  version: '0.1.0',
  getLauncherState: () => invoke('getLauncherState'),
  recheckHardware: () => invoke('recheckHardware'),
  installEngine: (fromStep, useCpu) => invoke('installEngine', fromStep, useCpu),
  restartEngine: () => invoke('restartEngine'),
  getSettings: () => invoke('getSettings'),
  saveSettings: (s) => invoke('saveSettings', s),
  chooseDataDir: () => invoke('chooseDataDir'),
  engineRequest: (method, path, body) => invoke('engineRequest', method, path, body),
  subscribeRun(runId, onEvent) {
    let subId: number | null = null;
    let closed = false;
    const off = listen<{ subId: number; event: unknown }>('aiw:run-event', (m) => {
      if (m.subId === subId) onEvent(m.event);
    });
    void invoke('subscribe', runId).then((id: number) => {
      subId = id;
      if (closed) void invoke('unsubscribe', id);
    });
    return () => {
      closed = true;
      off();
      if (subId !== null) void invoke('unsubscribe', subId);
    };
  },
  onLauncherState: (cb) => listen<LauncherState>('aiw:launcher-state', cb),
  onInstallEvent: (cb) => listen<InstallEvent>('aiw:install-event', cb),
  onQuitting: (cb) => listen<null>('aiw:quitting', () => cb()),
  downloadDataset: (key) => invoke('downloadDataset', key),
  cancelDownload: (key) => invoke('cancelDownload', key),
  chooseTextSource: (kind) => invoke('chooseTextSource', kind),
  chooseSharePath: (kind, defaultName) => invoke('chooseSharePath', kind, defaultName),
  onDatasetEvent: (cb) => listen<DatasetEvent>('aiw:dataset-event', cb),
  downloadOpenModel: (key) => invoke('downloadOpenModel', key),
  cancelModelDownload: (key) => invoke('cancelModelDownload', key),
  onModelEvent: (cb) => listen<DatasetEvent>('aiw:model-event', cb),
  quitApp: () => invoke('quitApp'),
  markTutorialSeen: () => invoke('markTutorialSeen'),
  getUpdateState: () => invoke('getUpdateState'),
  checkForUpdates: () => invoke('checkForUpdates'),
  downloadUpdate: () => invoke('downloadUpdate'),
  installUpdate: () => invoke('installUpdate'),
  openDownloadPage: () => invoke('openDownloadPage'),
  onUpdateState: (cb) => listen<UpdateState>('aiw:update-state', cb),
  getPhoneAccess: () => invoke('getPhoneAccess'),
  setPhoneAccess: (on) => invoke('setPhoneAccess', on),
  newPhoneCode: () => invoke('newPhoneCode'),
  unpairPhone: (id) => invoke('unpairPhone', id),
  onPhoneAccess: (cb) => listen<PhoneAccessState>('aiw:phone-access', cb),
  onRunsChanged: (cb) => listen<PhoneChange>('aiw:runs-changed', cb),
};

contextBridge.exposeInMainWorld('aiw', api);
