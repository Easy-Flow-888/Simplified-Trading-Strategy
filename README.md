# Daily SMA50 / SMA200 report

Every weekday night GitHub runs `tracker.py`. It downloads daily closes for the tickers in
`watchlist.csv`, compares each to its 20-, 50- and 200-day simple moving average, emails you a
summary (plus a second email when something is close to its SMA50 or SMA200) and publishes the same report as a mobile-friendly webpage. No server needed.

## Files
| File | Purpose |
|---|---|
| `watchlist.csv` | What is tracked. Columns `id,ticker,name`: put an ISIN or a Yahoo ticker in `id`. |
| `isin_map.csv` | Created by the first run: which Yahoo listing each ISIN was matched to. |
| `tracker.py` | Fetches data, calculates, builds the webpage, sends the email. |
| `requirements.txt` | Python packages. |
| `.github/workflows/daily.yml` | The schedule (Mon-Fri 21:30 UTC = 22:30 Brussels in winter, 23:30 in summer). |
| `docs/index.html` | Created by the first run. This is the webpage. |

## Setup (about 15 minutes)

**1. Create the repository.** On github.com click New repository, name it `sma-tracker`, choose
**Public** (free GitHub Pages needs a public repo, which means your watchlist is visible; see the
note at the end), and tick "Add a README"... then skip that tick if you will upload this README.

**2. Upload the files.** Add file > Upload files: drag in `watchlist.csv`, `tracker.py`,
`requirements.txt`, `README.md`. The workflow file lives in a hidden folder, so create it by hand:
Add file > Create new file, type `.github/workflows/daily.yml` as the name (typing the slashes
makes the folders), paste the contents of `daily.yml`, and commit.

**3. Get email credentials.** Gmail example: turn on 2-Step Verification, then create an
**App password** at myaccount.google.com/apppasswords. Use that 16-character password below,
never your normal one. Other providers work too; use their SMTP host and port.

**4. Add secrets.** Repository > Settings > Secrets and variables > Actions > New repository secret:

| Name | Example |
|---|---|
| `SMTP_HOST` | `smtp.gmail.com` |
| `SMTP_PORT` | `465` |
| `SMTP_USER` | `you@gmail.com` |
| `SMTP_PASSWORD` | the 16-character app password |
| `EMAIL_TO` | where the report should arrive |
| `EMAIL_FROM` | optional, defaults to `SMTP_USER` |

**5. Test it.** Actions tab > "Daily SMA report" > Run workflow > tick **force** > Run.
After about a minute you should get an email. A red cross means something failed: open the run and
read the log, and you will also get a short failure email.

**6. Turn on the webpage.** Settings > Pages > Deploy from a branch > branch `main`, folder `/docs` > Save.
Your address appears at the top of that page (`https://YOUR-NAME.github.io/sma-tracker/`).
Then add it as a variable (Settings > Secrets and variables > Actions > **Variables** tab >
New variable) named `PAGE_URL` so every email links to it.

From now on it runs by itself. Change tickers any time by editing `watchlist.csv` on GitHub.

## ISINs and tickers
- Put an **ISIN** (e.g. `IE00B4L5Y983`) or a **Yahoo ticker** (e.g. `GOOGL`, `UCB.BR`) in the `id` column. Names are optional; they are filled in from Yahoo.
- The first run looks each new ISIN up on Yahoo Finance and saves the match in `isin_map.csv`. The first email lists every match under "New ISINs matched", so **check that list once**.
- One ISIN can trade on several exchanges and currencies. The script prefers Amsterdam, Xetra, Paris, Brussels, Milan, Frankfurt, Swiss, then London (US exchanges for US ISINs). To force a specific listing, type its Yahoo ticker in the `ticker` column of that row, e.g. `IE00B4L5Y983,IWDA.AS,`. To redo a match, delete its line in `isin_map.csv`.
- Some ISINs have no Yahoo listing (certain ETCs and bonds). They show up under "Data issues"; add a ticker by hand or remove them.
- Yahoo ticker suffixes: Amsterdam `.AS`, Paris `.PA`, Brussels `.BR`, Xetra `.DE`, Milan `.MI`, London `.L`. London prices are often in pence.

## The two emails
1. **Daily report**: crossovers since the previous close (price through SMA20 / SMA50 / SMA200, golden and death cross), and every ticker ranked by distance from SMA200 with 20D / 50D / 200D columns.
2. **Proximity email**: sent only when at least one ticker closes within **+/-5%** of its SMA50 **or** SMA200. Inside-band values are highlighted. Change the band under Settings > Secrets and variables > Actions > Variables: add `NEAR_PCT` (e.g. `3`).

## How the numbers are defined
- Closes are **adjusted** (splits and dividends), 2 years of history.
- SMA = plain average of the last 20 / 50 / 200 closes, including today.
- **vs 200D** = close / SMA200 - 1 (same for 20D and 50D). "above 41d" = the 41st consecutive close above it. A `+` (e.g. `301d+`) means no cross inside the 2-year window.
- **Crossover** = price on the other side of the SMA than at the previous close. **Golden / death cross** = SMA50 moved above / below SMA200 since the previous close.
- Too few closes: the shorter averages are still shown and SMA200 says "needs 200 closes". Such tickers cannot trigger the SMA200 side of the proximity email.

## Local test
`pip install -r requirements.txt` then `python tracker.py --demo` prints a report from simulated data and writes `demo_report.html`.
