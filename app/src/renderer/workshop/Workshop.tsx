import { useEffect, useState } from 'react';

export function Workshop() {
  const [device, setDevice] = useState<string | null>(null);

  useEffect(() => {
    void window.aiw.engineRequest<{ device: string }>('GET', '/hardware').then((r) => {
      if (r.status === 200) setDevice(r.data.device);
    });
  }, []);

  return (
    <main className="workshop">
      <h1>Workshop</h1>
      {device && <p>Connected to the engine ({device})</p>}
      <p className="muted">The guided steps arrive in the next version.</p>
    </main>
  );
}
