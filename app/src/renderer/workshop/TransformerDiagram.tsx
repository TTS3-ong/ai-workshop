/** Tokens flow up through embedding, a stack of identical blocks, and a next-token guess. */
export function TransformerDiagram({ layers, heads, embd, context }: { layers: number; heads: number; embd: number; context: number }) {
  const box = (y: number, h: number, label: string, sub: string, highlight = false) => (
    <g>
      <rect x="40" y={y} width="220" height={h} rx="3" fill={highlight ? 'var(--paper)' : 'var(--raise)'} />
      <text x="150" y={y + h / 2 - 2} textAnchor="middle" fill={highlight ? 'var(--ink)' : 'var(--text)'} fontSize="12.5">{label}</text>
      <text x="150" y={y + h / 2 + 13} textAnchor="middle" fill={highlight ? 'var(--ink-muted)' : 'var(--muted)'} fontSize="10.5">{sub}</text>
    </g>
  );
  return (
    <svg viewBox="0 0 300 318" role="img" aria-label={`A Transformer with ${layers} blocks`}>
      <defs>
        <marker id="arr" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0,0 L8,4 L0,8 z" fill="var(--muted)" />
        </marker>
      </defs>
      {box(6, 40, 'Probabilities for the next token', 'one number per token in the vocabulary', true)}
      <rect x="28" y="66" width="244" height="150" rx="6" fill="none" stroke="var(--muted)" strokeDasharray="4 4" />
      <text x="264" y="84" textAnchor="end" fill="var(--muted)" fontSize="12">× {layers}</text>
      {box(96, 44, 'Feed-forward', 'works on each token by itself')}
      {box(158, 44, 'Attention', `${heads} heads look back at earlier tokens`)}
      {box(236, 40, 'Embedding', `each token becomes ${embd} numbers`)}
      <text x="150" y="306" textAnchor="middle" fill="var(--muted)" fontSize="11">up to {context} tokens of text go in</text>
      {[[236, 202], [158, 140], [96, 46]].map(([from, to]) => (
        <line key={from} x1="150" y1={from} x2="150" y2={to + 2} stroke="var(--muted)" strokeWidth="1.5" markerEnd="url(#arr)" />
      ))}
    </svg>
  );
}
