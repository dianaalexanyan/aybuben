/* One pointing finger is the pen. Any other hand lifts it.
 * Uses 3D joints, so a finger aimed at the camera still counts as straight. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Gesture = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
  // Fingertip distance from the wrist, compared with the middle joint: above 1 is stretched, below 1 is folded.
  const reach = (h, k) => dist(h[k + 3], h[0]) / (dist(h[k + 1], h[0]) || 1);

  /** How clearly one index finger points: index reach minus middle finger reach. */
  const pointing = (h) => (reach(h, 5) < 0.96 ? 0 : reach(h, 5) - reach(h, 9));

  function createPen({ settle = 70, patience = 350 } = {}) {
    let down = false, since = null, seen = -Infinity;
    /** world: 21 3D joints or null. Returns 'none', 'up' or 'down'. */
    function update(world, t) {
      if (!world) {
        if (t - seen <= patience) return down ? 'down' : 'up'; // a short dropout is not a lifted pen
        down = false; since = null; return 'none';
      }
      seen = t;
      const p = pointing(world), want = down ? p > 0.05 : p > 0.12; // two thresholds stop flicker
      if (want === down) since = null;
      else if (since === null) since = t;
      else if (t - since >= settle) { down = want; since = null; }
      return down ? 'down' : 'up';
    }
    return { update, changing: () => since !== null, reset: () => { down = false; since = null; seen = -Infinity; } };
  }
  return { createPen, pointing, reach };
});
