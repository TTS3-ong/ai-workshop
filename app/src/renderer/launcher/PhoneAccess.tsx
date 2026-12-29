import { useEffect, useState } from 'react';
import type { PhoneAccessState } from '../../shared/types';

/** Settings: let the phone app watch and control runs. Takes effect at once, without Save. */
export function PhoneAccess() {
  const [state, setState] = useState<PhoneAccessState | null>(null);
  const [code, setCode] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const off = window.aiw.onPhoneAccess((s) => {
      setState(s);
      setCode(null); // a phone was paired, so the code is used up
    });
    void window.aiw.getPhoneAccess().then((s) => {
      setState(s);
      if (s.enabled && s.phones.length === 0) void window.aiw.newPhoneCode().then(setCode);
    });
    return off;
  }, []);
  if (!state) return null;

  const toggle = async (on: boolean) => {
    setBusy(true);
    setCode(null);
    const s = await window.aiw.setPhoneAccess(on);
    setState(s);
    if (on && s.phones.length === 0) setCode(await window.aiw.newPhoneCode());
    setBusy(false);
  };

  return (
    <div className="field phone-access">
      <span className="label">Phone access</span>
      <label className="check">
        <input type="checkbox" checked={state.enabled} disabled={busy} onChange={(e) => void toggle(e.target.checked)} />
        <span>Watch and control runs with the phone app, in the same Wi-Fi</span>
      </label>
      {state.error && (
        <p className="field-error" role="alert">
          {state.error}
        </p>
      )}
      {state.enabled && !state.error && (
        <>
          {code ? (
            <div className="phone-code">
              <img src={code} alt="QR code to pair a phone" width={190} height={190} />
              <p className="hint">
                Scan this with the AI Workshop app on your phone. It works once, for 10 minutes. If your computer asks, allow access on private
                networks.
              </p>
            </div>
          ) : (
            <div className="row-actions">
              <button onClick={() => void window.aiw.newPhoneCode().then(setCode)}>Pair a phone</button>
            </div>
          )}
          {state.phones.length > 0 && (
            <ul className="phones" aria-label="Paired phones">
              {state.phones.map((p) => (
                <li key={p.id}>
                  <span>{p.name}</span>
                  <button aria-label={`Unpair ${p.name}`} onClick={() => void window.aiw.unpairPhone(p.id).then(setState)}>
                    Unpair
                  </button>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </div>
  );
}
