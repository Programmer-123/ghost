// The clip: a viewfinder-framed drop target until one is chosen, then the chosen clip with a preview. Drops
// are caught anywhere on the page (upload-form.tsx); `dragging` lights the frame (a white hairline and a
// faint white wash) while a file is over it. Orange = what the player did, so the player's own clip is
// marked in orange.

import { useCallback, useRef, useState } from "react";
import { FileVideo, Upload, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { CLIP_ACCEPT, MAX_CLIP_BYTES, formatBytes } from "./process-clip";

export function ClipDrop({
  file,
  dragging,
  disabled,
  error,
  onPick,
  onClear,
}: {
  file: File | null;
  dragging: boolean;
  disabled: boolean;
  /** Why the last file picked can't be used, or null. */
  error: string | null;
  onPick: (file: File) => void;
  onClear: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const highlight = dragging && !disabled;
  const choose = () => inputRef.current?.click();

  return (
    <section aria-labelledby="clip-heading" className="flex flex-col gap-4">
      <div className="upload-clip-frame ghost-hud" data-lit={highlight}>
        <div className="upload-head">
          <h2 id="clip-heading">
            <span aria-hidden className="upload-index">
              01
            </span>
            Your video
          </h2>
        </div>
        <input
          ref={inputRef}
          type="file"
          accept={CLIP_ACCEPT}
          hidden
          onChange={(event) => {
            const picked = event.target.files?.[0];
            event.target.value = ""; // so picking the same file again still counts
            if (picked) onPick(picked);
          }}
        />
        {file ? (
          <div className="upload-selected">
            <ClipPreview key={`${file.name}:${file.size}:${file.lastModified}`} file={file} />
            <div className="flex min-w-0 flex-col gap-2">
              <p className="upload-mark">Your swing</p>
              <p className="upload-selected-name" title={file.name}>
                {file.name}
              </p>
              <p className="upload-size">{highlight ? "Drop to use the new video instead" : formatBytes(file.size)}</p>
              <div className="mt-3 flex flex-wrap gap-2">
                <Button type="button" variant="outline" disabled={disabled} onClick={choose}>
                  Choose another
                </Button>
                <Button type="button" variant="ghost" disabled={disabled} onClick={onClear}>
                  <X data-icon="inline-start" strokeWidth={1.5} />
                  Remove
                </Button>
              </div>
            </div>
          </div>
        ) : (
          <div className="upload-dropzone">
            <Upload aria-hidden className="upload-glyph size-8" strokeWidth={1} />
            <div className="flex flex-col items-center gap-3">
              <p className="upload-prompt">{highlight ? "Drop to use this video" : "Drop your swing video here"}</p>
              <p className="upload-formats">MOV, MP4, M4V or AVI · up to {formatBytes(MAX_CLIP_BYTES)}</p>
            </div>
            <Button type="button" variant="outline" disabled={disabled} onClick={choose}>
              <FileVideo data-icon="inline-start" strokeWidth={1.5} />
              Choose a video
            </Button>
          </div>
        )}
      </div>
      {error && (
        <p role="alert" className="upload-problem">
          {error}
        </p>
      )}
    </section>
  );
}

/** The chosen clip, playable when this browser can decode it (an iPhone HEVC .mov may not be). */
function ClipPreview({ file }: { file: File }) {
  const [playable, setPlayable] = useState(true);
  // A fresh object URL each time the video is attached, revoked when it's detached.
  const attach = useCallback(
    (video: HTMLVideoElement | null) => {
      if (!video) return;
      const url = URL.createObjectURL(file);
      video.src = `${url}#t=0.1`; // show a frame, not black, before it plays
      return () => URL.revokeObjectURL(url);
    },
    [file],
  );

  return (
    <div className="upload-preview">
      {playable ? (
        <video
          ref={attach}
          aria-label={`Preview of ${file.name}`}
          className="size-full object-contain"
          controls
          muted
          playsInline
          preload="metadata"
          onError={() => setPlayable(false)}
          onLoadedMetadata={(event) => {
            if (event.currentTarget.videoWidth === 0) setPlayable(false);
          }}
        />
      ) : (
        <div className="upload-preview-none">
          <FileVideo aria-hidden className="size-6" strokeWidth={1} />
          <p>No preview in this browser. That’s fine: the service decodes it itself.</p>
        </div>
      )}
    </div>
  );
}
