"use client";

import { useSignal } from "./phone";

/** Said once, small, while the phone has no signal, so nobody stops counting to wait for it. */
export function NoSignal({ className }: { className?: string }) {
  const signal = useSignal();
  return (
    <div role="status" className={className}>
      {!signal && <p className="pb-2 text-[13.5px] leading-relaxed text-(--soft)">No signal. Counting and saving still work.</p>}
    </div>
  );
}
