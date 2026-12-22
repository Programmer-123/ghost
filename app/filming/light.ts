// How bright a picture is, from 0 (black) to 255 (white): shrunk to a few dots and averaged, which costs next to nothing.

let small: CanvasRenderingContext2D | null = null;
const SIDE = 16;

export function lightOf(picture: HTMLCanvasElement): number {
  small ??= Object.assign(document.createElement("canvas"), { width: SIDE, height: SIDE }).getContext("2d", { willReadFrequently: true });
  if (!small) return 255;
  small.drawImage(picture, 0, 0, SIDE, SIDE);
  const { data } = small.getImageData(0, 0, SIDE, SIDE);
  let sum = 0;
  for (let i = 0; i < data.length; i += 4) sum += 0.3 * data[i] + 0.59 * data[i + 1] + 0.11 * data[i + 2];
  return sum / (SIDE * SIDE);
}
