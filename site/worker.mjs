// What Cloudflare runs: the front door for every page, and the kinds of object the coaches' saved players live in.
// Everything they do is in keep/, which has no Cloudflare in it and is tested without it.

import { DurableObject } from "cloudflare:workers";
import door from "./front-door.mjs";
import { Book } from "./keep/book.mjs";
import { Door } from "./keep/door.mjs";
import { Gate } from "./keep/gate.mjs";
import { storeOf } from "./keep/keep.mjs";
import { Post } from "./keep/post.mjs";

export default door;

export class KeepBook extends DurableObject {
  #book = new Book(this.ctx.storage, { close: (name, book) => storeOf(this.env).door(name).erase(book), shut: (address, book) => storeOf(this.env).post?.(address).ask("erase", book) });
  ask(...question) {
    return this.#book.ask(...question);
  }
  alarm() {
    return this.#book.alarm();
  }
}

export class KeepDoor extends DurableObject {
  #door = new Door(this.ctx.storage);
  put(door) {
    return this.#door.put(door);
  }
  take() {
    return this.#door.take();
  }
  erase(book) {
    return this.#door.erase(book);
  }
  alarm() {
    return this.#door.alarm();
  }
}

export class KeepGate extends DurableObject {
  #gate = new Gate(this.ctx.storage);
  let(who) {
    return this.#gate.let(who);
  }
  alarm() {
    return this.#gate.alarm();
  }
}

export class KeepPost extends DurableObject {
  #post = new Post(this.ctx.storage);
  ask(...question) {
    return this.#post.ask(...question);
  }
  alarm() {
    return this.#post.alarm();
  }
}
