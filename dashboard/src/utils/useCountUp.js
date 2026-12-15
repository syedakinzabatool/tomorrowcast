import { useEffect, useRef, useState } from "react";
import { animate } from "framer-motion";

// Animates a number from its previous rendered value to `target` whenever
// target changes (e.g. a fresh hourly forecast lands) -- framer-motion's
// plain tween (not a full MotionValue/motion.span), since callers just
// need a number to run through their own formatter each frame.
export function useCountUp(target, duration = 0.7) {
  const [value, setValue] = useState(target ?? 0);
  const prev = useRef(target ?? 0);

  useEffect(() => {
    if (target === null || target === undefined || Number.isNaN(target)) return undefined;
    const controls = animate(prev.current, target, {
      duration,
      ease: [0.22, 1, 0.36, 1],
      onUpdate: setValue,
    });
    prev.current = target;
    return () => controls.stop();
  }, [target, duration]);

  return value;
}
