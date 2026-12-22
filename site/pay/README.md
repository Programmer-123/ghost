# Taking payments

Off until somebody turns it on. While `mode` in `offers.json` is `off`, the site has no prices page and no order page,
nothing links to one, and `/api/pay/` doesn't answer.

Stripe takes the money on its own page and holds the only record of who paid. There is no database of buyers here, no
card number, and one secret: `STRIPE_KEY`, typed into Cloudflare and nowhere else.

| File | What it does |
|---|---|
| `offers.json` | What is for sale: names, prices in pence, what's included, days to cancel. **Prices are changed here and nowhere else.** `null` = not for sale. |
| `rules.mjs` | Checks that file, so a mistake stops the build. Order numbers, and the last moment to cancel. |
| `pay.mjs` | What the pages can ask for, under `/api/pay/`. |
| `stripe.mjs` | Talks to Stripe: one retry, and nothing happens twice. |
| `pages.mjs`, `buy.ts`, `order.ts`, `orders.ts`, `pay.css` | `/pay/`, the prices, and `/order/`, a buyer's own order: receipt, cancel, refund, new card. |
| `fake-stripe.mjs` | A pretend Stripe for the tests. |

## Turning it on

Testing first. No real money can move in `test`, and a live key is refused there.

1. In Stripe, in the test view: [Public details](https://dashboard.stripe.com/settings/public). Put in `https://getregroove.com/terms/` as the terms and `https://getregroove.com/privacy/` as the privacy notice. Stripe won't start a payment without the first.
2. [Customer portal](https://dashboard.stripe.com/settings/billing/portal): press Save once. The page for a new card needs it.
3. [API keys](https://dashboard.stripe.com/apikeys): create a key with custom permissions. **Write** on Checkout Sessions, Charges and Refunds, Subscriptions and Customer portal, **Read** on PaymentIntents and Invoices, nothing else.
4. In Cloudflare: Workers > `ghost` > Settings > Variables and Secrets > Add > type **Secret**, name `STRIPE_KEY`, and paste the key.
5. Put prices in `offers.json`, set `mode` to `test`, and merge. The yellow band at the top of https://getregroove.com/pay/ lists anything still missing. Nothing on the site links to it.
6. Buy and cancel each offer with card 4242 4242 4242 4242. Look at the receipt: the order number should be on it.

Then for real, once the owner has said yes:

7. The seller's details have to be set (`../README.md`). The build stops without them.
8. Do 1 to 4 again in Stripe's live view. The key starts with `rk_live_`: one that can do everything (`sk_live_`) is refused.
9. In Stripe, Settings > Business > Customer emails: turn on **Successful payments** and **Refunds**. In Settings > Billing, turn on the emails for a card that fails.
10. Set `mode` to `live` and merge. Buy the cheapest thing with a real card, and cancel it.

`https://getregroove.com/api/pay/ready` answers the same list as the yellow band, in either mode.

**To stop selling, set the price to `null`, and leave `mode` on `live`.** Turning it `off` would take away the page people
cancel on.

## What happens when

| Somebody | What they get |
|---|---|
| Pays for a fix | One payment. **Cancel and get a refund** works until the end of the 14th day after they paid, in London, and gives everything back at once |
| Asks for their money back because the count didn't go up | An email from them. Refund it in Stripe: Payments > the payment > Refund. Their order page then says so |
| Pays monthly as a coach | **Stop paying** keeps the month they've paid for, then ends. They can change their mind until then |
| Has a card that fails | The page says so and opens Stripe's page for a new one. **Not paying never locks or deletes a player list** |
| Loses the page | The order number and the email they paid with open it on any phone |

A refund doesn't give back Stripe's own fee.

## A payment and an account

An order needs no account. When a coach is signed in, their payment carries `account`, the random id `who()` in
`../keep/keep.mjs` gives. `GET /api/pay/plan` says whether whoever is signed in is paying, `POST /api/pay/link` puts an
earlier payment on their account, and `leave()` stops the payments before an account is deleted. If Stripe doesn't
answer, it says so, and the account should stay until it does.

## Trying it

```
node --test site/pay/pay.test.mjs
```

```
CHROMIUM=/path/to/chromium node site/pay/check.mjs
```

The second plays the whole journey in a browser at phone size, with made-up prices. To have Stripe's own test server
check every call as well, run [stripe-mock](https://github.com/stripe/stripe-mock) and set `STRIPE_MOCK=http://127.0.0.1:12111` for the first.
**Neither has met the real Stripe.** Step 6 above is the first time it will.
