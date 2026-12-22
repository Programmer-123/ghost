// The coach's way in: a passkey, which is their face, fingerprint or the code they unlock with. Beside proving that it is
// them, a passkey can give this site a secret of its own that never changes and never leaves their devices (WebAuthn's
// "prf"). That secret opens their box, so there is no password for them to remember or for us to hold.
//
// Not every browser can do that yet. Those get a spare key instead (account.tsx).

import { BRAND } from "../coach/brand";
import { day } from "../coach/words";
import { random } from "./lock";

type Bytes = Uint8Array<ArrayBuffer>;
/** "stopped" = they closed it, or had no passkey for this site; a browser won't say which. "can't" = this browser, or
 *  where they keep passkeys, can't give the secret. "again" = the passkey is made, and needs one more tap. */
export type PasskeyWhy = "stopped" | "can't" | "again";
export class PasskeyTrouble extends Error {
  constructor(
    readonly why: PasskeyWhy,
    readonly id?: Bytes,
  ) {
    super(why);
  }
}

/** What the secret is asked for with. The same for everybody, and changing it would lock every coach out. */
const purpose = () => new TextEncoder().encode("regroove keep v1 passkey");
const rpId = () => window.location.hostname;

/** False when it is certain not to work here, so nobody is asked to make one for nothing. */
export async function canPasskey(): Promise<boolean> {
  if (typeof PublicKeyCredential !== "function" || !navigator.credentials) return false;
  const able = await PublicKeyCredential.getClientCapabilities?.().catch(() => null);
  return able?.["extension:prf"] !== false;
}

const secretIn = (c: PublicKeyCredential): Bytes | null => {
  const first = c.getClientExtensionResults().prf?.results?.first;
  return first ? new Uint8Array(first instanceof ArrayBuffer ? first : new Uint8Array(first.buffer, first.byteOffset, first.byteLength)) : null;
};
const why = (e: unknown): never => {
  const name = (e as Error | null)?.name;
  throw e instanceof PasskeyTrouble ? e : new PasskeyTrouble(name === "NotAllowedError" || name === "AbortError" ? "stopped" : "can't");
};

/** The secret from a passkey they already have: any for this site, or the one named. */
export async function askPasskey(id?: Bytes): Promise<Bytes> {
  const got = (await navigator.credentials
    .get({
      publicKey: {
        challenge: random(32), // nothing on the server checks it: what shows who they are is the secret
        rpId: rpId(),
        userVerification: "required",
        ...(id ? { allowCredentials: [{ type: "public-key" as const, id }] } : {}),
        extensions: { prf: { eval: { first: purpose() } } },
      },
    })
    .catch(why)) as PublicKeyCredential | null;
  const secret = got && secretIn(got);
  if (!secret) throw new PasskeyTrouble("can't");
  return secret;
}

/** Makes a passkey, and gives its secret. `coach` is the name they'll see beside it in their list of passkeys. */
export async function makePasskey(coach: string): Promise<Bytes> {
  const name = `${coach || "Your players"}, ${day(Date.now())}`;
  const made = (await navigator.credentials
    .create({
      publicKey: {
        rp: { id: rpId(), name: BRAND },
        user: { id: random(32), name, displayName: name },
        challenge: random(32),
        pubKeyCredParams: [-7, -8, -257].map((alg) => ({ type: "public-key" as const, alg })),
        authenticatorSelection: { residentKey: "required", requireResidentKey: true, userVerification: "required" },
        extensions: { prf: { eval: { first: purpose() } } },
      },
    })
    .catch(why)) as PublicKeyCredential | null;
  if (!made) throw new PasskeyTrouble("can't");
  const secret = secretIn(made);
  if (secret) return secret;
  const id = new Uint8Array(made.rawId.slice(0));
  if (!made.getClientExtensionResults().prf?.enabled) {
    forgetPasskey(id);
    throw new PasskeyTrouble("can't");
  }
  // Some make the passkey first and only give its secret when it is used.
  return askPasskey(id).catch((e) => {
    throw e instanceof PasskeyTrouble && e.why === "stopped" ? new PasskeyTrouble("again", id) : e;
  });
}

/** Asks the phone to take a passkey that opens nothing out of its list. Where it can't, it stays, and does no harm. */
export function forgetPasskey(id: Bytes) {
  const credentialId = btoa(String.fromCharCode(...id)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  (PublicKeyCredential as unknown as { signalUnknownCredential?: (o: { rpId: string; credentialId: string }) => Promise<void> }).signalUnknownCredential?.({ rpId: rpId(), credentialId }).catch(() => {});
}
