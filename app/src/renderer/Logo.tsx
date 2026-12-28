import svg from './assets/logo.svg?raw';

/** The app's mark: "ai" cut into two tokens. Decorative: the name next to it carries the meaning. */
export function Logo({ size }: { size: number }) {
  return <span className="logo" aria-hidden="true" style={{ width: size, height: size }} dangerouslySetInnerHTML={{ __html: svg }} />;
}
