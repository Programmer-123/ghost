// Turning a picture a coach picks into the small square that goes on reports: their face, or the club's badge. All of it
// happens on this phone. A badge is often cut out with nothing behind it, and a dark one would vanish on a black page,
// so what goes behind it is worked out here, and the coach can change it. `lookAt` asks nothing of a browser, so
// photo.test.ts can run it.

import { MOST_ZOOM, SQUARE, WHOLE, filling, place, type Size, type View } from "./frame";

/** Pixels each way: sharp in the biggest place it goes, the top of a report, and no bigger. */
export const PHOTO_PX = 480;
/** What shows through the holes in a badge, and at the sides of one that doesn't fill the square. */
export type Behind = "black" | "white";
export type Look = { seeThrough: boolean; behind: Behind };
export type Picked = { file: File; image: HTMLImageElement; size: Size; view: View } & Look;

/** How bright a pixel is, 0 to 1, as WCAG measures contrast. Under 0.1 is less than 3 to 1 on black: hard to see. */
function light(r: number, g: number, b: number): number {
  const [x, y, z] = [r, g, b].map((v) => (v <= 10 ? v / 3294.6 : ((v / 255 + 0.055) / 1.055) ** 2.4));
  return 0.2126 * x + 0.7152 * y + 0.0722 * z;
}
const DARK = 0.1;

/** What a picture is, from its pixels (red, green, blue, solid; a row at a time, `w` across). */
export function lookAt(px: ArrayLike<number>, w: number): Look {
  const h = px.length / 4 / w;
  const solid = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && px[4 * (y * w + x) + 3] >= 128;
  let [holes, edge, dark] = [0, 0, 0];
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      if (!solid(x, y)) holes += 1;
      else if (!solid(x - 1, y) || !solid(x + 1, y) || !solid(x, y - 1) || !solid(x, y + 1)) {
        edge += 1;
        const i = 4 * (y * w + x);
        if (light(px[i], px[i + 1], px[i + 2]) < DARK) dark += 1;
      }
    }
  }
  // Under one in a hundred is a rounded corner or a stray pixel, not a badge with nothing behind it.
  if (holes > 0.01 * w * h) return { seeThrough: true, behind: 2 * dark > edge ? "white" : "black" };
  // A logo saved on white has white corners, and more white is what belongs beside it.
  const corners = [0, w - 1, (h - 1) * w, h * w - 1];
  return { seeThrough: false, behind: corners.every((c) => [0, 1, 2].every((k) => px[4 * c + k] > 238)) ? "white" : "black" };
}

function sheet(w: number, h: number): CanvasRenderingContext2D | null {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  return canvas.getContext("2d");
}

/** A picture from the coach's phone, opened at `url` and framed to start with: a photo fills the square from its middle,
 *  and a badge shows whole. Null when this browser can't read it. */
export async function openPhoto(file: File, url: string): Promise<Picked | null> {
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
    const size = { w: image.naturalWidth, h: image.naturalHeight };
    const k = Math.min(1, 96 / Math.max(size.w, size.h));
    const [w, h] = [Math.max(1, Math.round(size.w * k)), Math.max(1, Math.round(size.h * k))];
    const g = sheet(w, h);
    if (!g || !size.w || !size.h) return null;
    g.drawImage(image, 0, 0, w, h);
    const look = lookAt(g.getImageData(0, 0, w, h).data, w);
    const badge = look.seeThrough || look.behind === "white";
    return { file, image, size, view: badge ? WHOLE : { ...WHOLE, zoom: Math.min(MOST_ZOOM, filling(size, SQUARE)) }, ...look };
  } catch {
    return null;
  }
}

/** The square as it was framed, with nothing see-through left in it. A badge keeps its sharp edges as a PNG, where that
 *  is still small. */
export async function squareOf({ image, size, view, behind, seeThrough }: Picked): Promise<Blob | null> {
  const g = sheet(PHOTO_PX, PHOTO_PX);
  if (!g) return null;
  g.fillStyle = behind;
  g.fillRect(0, 0, PHOTO_PX, PHOTO_PX);
  g.imageSmoothingQuality = "high";
  const at = place(view, size, PHOTO_PX, PHOTO_PX);
  g.drawImage(image, at.left, at.top, at.width, at.height);
  const as = (type: string) => new Promise<Blob | null>((done) => g.canvas.toBlob(done, type, 0.9));
  const png = seeThrough ? await as("image/png") : null;
  return png && png.size < 200_000 ? png : as("image/jpeg");
}
