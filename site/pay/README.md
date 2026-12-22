# Taking payments

Off until somebody turns it on. While `mode` in `offers.json` is `off`, the site has no prices page and no order page,
nothing links to one, and `/api/pay/` doesn't answer.

Stripe takes the money on its own page and holds the only record of who paid. There is no database of buyers here, no
card number, and one secret: `STRIPE_KEY`, typed into Cloudflare and nowhere else.

| File | What it does |
|---|---|
| `offers.json` | What is for sale: names, prices in pence, what's included, days to cancel. **Prices are changed here and nowhere else.** `null` = not for sale. `"link": true` = not on the prices page, only at `/pay/#its-id`, for sending to one person. `freePlayers` = how many players a coach has before being told what it costs. |
| `rules.mjs` | Checks that file, so a mistake stops the build. Order numbers, and the last moment to cancel. |
| `pay.mjs` | What the pages can ask for, under `/api/pay/`. |
| `stripe.mjs` | Talks to Stripe: one retry, and nothing happens twice. |
| `pages.mjs`, `buy.ts`, `order.ts`, `orders.ts`, `pay.css` | `/pay/`, the prices, and `/order/`, a buyer's own order: receipt, cancel, refund, new card, monthly to yearly. |
| `paying.ts` | Whether to tell a coach what it costs, on their players page (`app/coach/pay-note.tsx`). |
| `fake-stripe.mjs` | A pretend Stripe for the tests. |

## Turning it on

Testing first. No real money can move in `test`, and a live key is refused there.

1. In Stripe, in the test view: [Public details](https://dashboard.stripe.com/settings/public). Put in `https://getregroove.com/terms/` as the terms and `https://getregroove.com/privacy/` as the privacy notice. Stripe won't start a payment without the first.
2. [API keys](https://dashboard.stripe.com/apikeys): create a key with custom permissions. **Write** on Checkout Sessions, Charges and Refunds, Subscriptions, Invoices and Prices, **Read** on PaymentIntents and SetupIntents, nothing else.
3. In Cloudflare: Workers > `ghost` > Settings > Variables and Secrets > Add > type **Secret**, name `STRIPE_KEY`, and paste the key.
4. Put prices in `offers.json`, set `mode` to `test`, and merge. The yellow band at the top of https://getregroove.com/pay/ lists anything still missing. Nothing on the site links to it.
5. Buy and cancel each offer with card 4242 4242 4242 4242. Look at the receipt: the order number should be on it.
6. Make a coach's card fail, and pay with a new one. In Stripe, open the subscription, give it the test card that can be saved but not charged (4000 0000 0000 0341), and bill it now by resetting its billing date. The order page should offer **Pay with a new card**, and 4242 should put it right.
7. Pay monthly, then press **Pay yearly instead**. The amount should be the year less what's left of the month, and one bill for that amount should be in Stripe. Do it again with 4000 0027 6000 3184, which always asks for the bank's check: the order page should give a link to finish on, and be yearly once that's done.

Then for real, once the owner has said yes:

8. The seller's details have to be set (`../README.md`). The build stops without them.
9. Do 1 to 3 again in Stripe's live view. The key starts with `rk_live_`: one that can do everything (`sk_live_`) is refused.
10. In Stripe, Settings > Business > Customer emails: turn on **Successful payments** and **Refunds**. In Settings > Billing, turn on the emails for a card that fails, and the reminder before a yearly payment renews.
11. In [your own notifications](https://dashboard.stripe.com/settings/communication-preferences): turn on an email for each payment. **Nothing else tells you somebody has bought.**
12. Change the answer to "What does it cost?" in `app/front/front.tsx`, which says it's free. Set `mode` to `live` and merge. Buy the cheapest thing with a real card, and cancel it.

`https://getregroove.com/api/pay/ready` answers the same list as the yellow band, in either mode.

**To stop selling, set the price to `null`, and leave `mode` on `live`.** Turning it `off` would take away the page people
cancel on. A payment page somebody already had open keeps the old price for up to half an hour.

## After each sale

The law wants a buyer to have the terms in a form they can keep, so a link isn't enough. When Stripe's email says that
somebody has paid for a fix, answer them within a day: a copy of the terms as a file, what court hire will cost, and
times for the first hour. What they typed about their shot, and their phone number, are on the payment in Stripe.

## What happens when

| Somebody | What they get |
|---|---|
| Pays for a fix | One payment. **Cancel and get a refund** works until the end of the 14th day after they paid, in London, and gives everything back at once |
| Asks for their money back because the count didn't go up | An email from them. Refund it in Stripe: Payments > the payment > Refund. Their order page then says so |
| Says the court hire doesn't suit them, after the 14 days | An email from them too, and the same refund. The terms promise it |
| Has closed the card a refund went to | The bank sends it back, sometimes weeks later. Their order page then says it didn't arrive and to email. Pay them another way |
| Pays monthly as a coach | **Stop paying** keeps the month they've paid for, then ends. They can change their mind until then |
| Pays for a year | The same, by the year. With `refundDays` above 0 on that offer, **Stop and get a refund** gives the whole of the last payment back inside that many days, and ends it at once |
| Wants to pay yearly instead of monthly | **Pay yearly instead** on their order. Stripe takes what's left of the month off, and they see the amount before they agree. It's one payment that changes, so it can't be charged twice. If the bank wants to check, or says no, they stay monthly until they've paid on Stripe's page, and after a day Stripe drops it |
| Wants to pay monthly instead of yearly | They stop, keep the year, and start monthly when it ends |
| Has more than the free players and doesn't pay | One sentence with the prices above their players, and **Not now**. It comes back when they add another. Never for a team's players, never to a player, and nothing is locked |
| Has a card that fails | **Pay with a new card** opens Stripe's page, charges the month that is owed and uses that card from then on. If they stop instead, the bill is cancelled too. **Not paying never locks or deletes a player list** |
| Pays twice, from two phones without signing in | Nothing stops it. Both are under the same email in Stripe: cancel one and refund it. On one phone, or signed in, the second payment is refused |
| Loses the page | The order number and the email they paid with open it on any phone |

A refund doesn't give back Stripe's own fee.

## A payment and an account

An order needs no account. When a coach is signed in, their payment carries `account`, the random id `who()` in
`../keep/keep.mjs` gives. Only `start`, `plan` and `link` are told who is signed in.

| Somebody | What they get |
|---|---|
| Signs in on another phone | Their payment on `/order/`, from `GET /api/pay/plan`, and the coach page doesn't ask them to pay. It isn't kept on that phone, so signing out takes it away |
| Paid before they signed in | **Add it to my account** on `/order/`, which asks `POST /api/pay/link`. Once it's on an account it stays there |
| Signs in and pays twice | The second is refused |
| Shuts a lost phone out | They get a new id, and `follow()` moves their payments to it first. If Stripe doesn't answer, the phone isn't shut out yet, and they try again |
| Deletes everything saved | `leave()` stops the payment at the end of the month or year they've paid for, before anything is deleted. If Stripe doesn't answer, nothing is deleted |
| Doesn't open Regroove for two years, and still pays | What they saved is deleted. The payment goes on, and the order number and their email still open it. Look for these in Stripe once a year |

## Trying it

```
node --test site/pay/pay.test.mjs
```

```
CHROMIUM=/path/to/chromium node site/pay/check.mjs
```

The second plays the whole journey in a browser at phone size, with made-up prices. `WEBKIT=~/.cache/regroove-webkit/pw_run.sh` instead of `CHROMIUM` plays it in Safari's engine (`../../tests/journeys/README.md`). To have Stripe's own test server
check the calls as well, run [stripe-mock](https://github.com/stripe/stripe-mock) and set `STRIPE_MOCK=http://127.0.0.1:12111` for the first.
It checks the outer names only, not the ones nested inside, which were read against Stripe's published types instead.
**None of this has met the real Stripe.** Steps 4 to 7 above are the first time it will.
