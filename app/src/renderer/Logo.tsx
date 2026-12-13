import svg from './assets/logo.svg?raw';

/** The app's [ai] mark. Decorative: the name next to it carries the meaning. */
export function Logo({ size }: { size: number }) {
  return <span className="logo" aria-hidden="true" style={{ width: size, height: size }} dangerouslySetInnerHTML={{ __html: svg }} />;
}
