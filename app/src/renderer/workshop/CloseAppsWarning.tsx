/** From this size on, the warning to close other programs is shown in the error colour. */
const BIG_MODEL_PARAMS = 100_000_000;

export function isBigModel(params: number | null): boolean {
  return params !== null && params >= BIG_MODEL_PARAMS;
}

/** Shown above the button that starts training or fine-tuning. */
export function CloseAppsWarning({ params }: { params: number | null }) {
  const big = isBigModel(params);
  return (
    <p className={big ? 'error-text close-apps' : 'muted close-apps'}>
      {big && (
        <>
          <strong>This is a big model: close everything else before you start.</strong>{' '}
        </>
      )}
      Close other programs before you start, especially games, video apps and browsers with many tabs. Training keeps
      your graphics card and memory fully busy. Other programs slow it down and can make it run out of memory.
    </p>
  );
}
