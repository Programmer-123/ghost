// A PDF made of pictures: each page is one picture that fills it, with the same words behind it where nobody sees
// them, so they can be searched, copied and read out, and the buttons drawn on it work as links. Written by hand
// because the page needs so little of what a PDF can do. No React and no browser calls, so pdf.test.ts can run it.

export type Words = { text: string; x: number; y: number; size: number };
export type Link = { url: string; x: number; y: number; w: number; h: number };
/** One page. `jpeg` is `px` wide and high; everything else is in the page's own units, from its top left corner. */
export type PdfPage = { jpeg: Uint8Array; px: readonly [w: number, h: number]; size: readonly [w: number, h: number]; words: readonly Words[]; links: readonly Link[] };

/** Units to a point, so a page 1080 units wide is 540 points. */
const PER_POINT = 2;

/** Text as a PDF keeps it. The words behind the picture are in the reader's own font, which has Western letters only. */
const plain = (s: string) =>
  [...s.replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/[\u2013\u2014\u2212]/g, "-").replace(/\u2192/g, "to")]
    .map((c) => {
      const n = c.codePointAt(0)!;
      if (c === "(" || c === ")" || c === "\\") return `\\${c}`;
      if (n >= 32 && n < 127) return c;
      return n >= 160 && n < 256 ? `\\${n.toString(8).padStart(3, "0")}` : "?";
    })
    .join("");
/** Any letters at all, for the file's own title. */
const wide = (s: string) => `<FEFF${[...s].flatMap((c) => c.split("")).map((c) => c.charCodeAt(0).toString(16).padStart(4, "0")).join("")}>`;

export function pdfOf(pages: readonly PdfPage[], { title, author }: { title: string; author: string }): Uint8Array<ArrayBuffer> {
  const text = new TextEncoder();
  const parts: Uint8Array[] = [];
  let long = 0;
  const put = (p: string | Uint8Array) => {
    const bytes = typeof p === "string" ? text.encode(p) : p;
    parts.push(bytes);
    long += bytes.length;
  };
  const at: number[] = [];
  const object = (id: number, dict: string, stream?: Uint8Array) => {
    at[id] = long;
    put(`${id} 0 obj\n${dict}\n`);
    if (stream) {
      put("stream\n");
      put(stream);
      put("\nendstream\n");
    }
    put("endobj\n");
  };
  const n = (v: number) => Number((v / PER_POINT).toFixed(2)).toString();

  // Bytes over 127 tell anything that carries the file that it isn't text.
  put("%PDF-1.4\n");
  put(new Uint8Array([37, 0xe2, 0xe3, 0xcf, 0xd3, 10]));
  // 1 the catalogue, 2 the list of pages, 3 the font, 4 the title; then three for each page, and after them the links.
  const FIRST = 5;
  let next = FIRST + pages.length * 3;
  const ids = pages.map((p, i) => ({ page: FIRST + i * 3, words: FIRST + i * 3 + 1, picture: FIRST + i * 3 + 2, links: p.links.map(() => next++) }));
  object(1, "<< /Type /Catalog /Pages 2 0 R /Lang (en-GB) /ViewerPreferences << /DisplayDocTitle true >> >>");
  object(2, `<< /Type /Pages /Count ${pages.length} /Kids [${ids.map((p) => `${p.page} 0 R`).join(" ")}] >>`);
  object(3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
  object(4, `<< /Title ${wide(title)} /Author ${wide(author)} >>`);
  pages.forEach((p, i) => {
    const id = ids[i];
    const [w, h] = p.size;
    const up = (y: number) => n(h - y); // a PDF measures up from the bottom
    object(id.page, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${n(w)} ${n(h)}] /Resources << /Font << /F 3 0 R >> /XObject << /P ${id.picture} 0 R >> >> /Contents ${id.words} 0 R /Annots [${id.links.map((l) => `${l} 0 R`).join(" ")}] >>`);
    const said = p.words.map((s) => `BT 3 Tr /F ${n(s.size)} Tf ${n(s.x)} ${up(s.y)} Td (${plain(s.text)}) Tj ET`);
    const content = text.encode(`q ${n(w)} 0 0 ${n(h)} 0 0 cm /P Do Q\n${said.join("\n")}`);
    object(id.words, `<< /Length ${content.length} >>`, content);
    object(id.picture, `<< /Type /XObject /Subtype /Image /Width ${p.px[0]} /Height ${p.px[1]} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${p.jpeg.length} >>`, p.jpeg);
    p.links.forEach((l, k) => object(id.links[k], `<< /Type /Annot /Subtype /Link /Border [0 0 0] /Rect [${n(l.x)} ${up(l.y + l.h)} ${n(l.x + l.w)} ${up(l.y)}] /A << /S /URI /URI (${plain(l.url)}) >> >>`));
  });
  const table = long;
  put(`xref\n0 ${next}\n0000000000 65535 f \n${Array.from({ length: next - 1 }, (_, i) => `${String(at[i + 1]).padStart(10, "0")} 00000 n \n`).join("")}`);
  put(`trailer\n<< /Size ${next} /Root 1 0 R /Info 4 0 R >>\nstartxref\n${table}\n%%EOF\n`);
  const out = new Uint8Array(long);
  let to = 0;
  for (const p of parts) {
    out.set(p, to);
    to += p.length;
  }
  return out;
}
