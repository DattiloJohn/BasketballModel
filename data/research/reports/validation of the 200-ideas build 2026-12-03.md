# Validation of the 200-ideas build against the raw data (2026-12-03)

The question was whether the functions built for the 200-ideas report
(`200 research ideas 2026-11-16.md`) tie back to the raw data. The coverage table (§7) says, module
by module, what was checked on real data and what could not be yet. Each check below compares what our
code produces with an independent figure from the source: the NBA's own box scores, its advanced box
scores, the final scores, what actually happened next (who played, which team a traded player
played for) or a known fact. Every function that takes a date was also run on real data twice, once
on everything and once with every later game removed: the outputs must match exactly.

Scripts: run from the session scratchpad on the saved raw files and a read-only warehouse. Nothing
was loaded into the warehouse and nothing was committed.

## Verdict

| Source | Ties to the raw data? | Worst figure |
|---|---|---|
| Play-by-play → stints (team counts, points) | Yes, after a fix (12-04) | Every saved game, 2010-11 to 2026-27: team cells 99.4-100% per season. Points now come from each play: the running score the old rule used is garbled in the feed from 2016-17 (swapped free-throw scores, stray scores), which put 14% of 2017-18 games off the final |
| Play-by-play → player counts | Yes | Every saved game: points, rebounds, FGA, FTA, turnovers 99.8-100% per season (99.993% pooled); assists 99.4% in the worst season (2026-27) |
| Stints → player plus-minus | Yes, with a known gap | Every saved game: 99.37% pooled; 97.1% in 2017-18 (64 of its 145 games with a miss are the box score's own) and 98.2-98.3% in 2024-25 to 2026-27 (the box's rule for plays at a substitution changed; §8) |
| Stints → on-court points (NBA advanced) | Yes | 99.7% within one point |
| Research functions on stints: leakage | Yes | rapm, on_off, pair_ratings, lineup_history, with_without unchanged by later games |
| Win probability (idea 66) | After a fix | Was overconfident; the margin SD is now fitted to in-game results |
| Shot zones, officials, attendance, period scores (20, 21, 63, 64, 67, 69, 70) | Yes | zones = box FGA, FGM, 3PA, 3PM in every team-game |
| Warehouse-only research functions: leakage | Yes, after a fix | `kalman_rates` read the whole frame without priors; priors now required |
| Official injury reports (ideas 3, 46, 48, 51, 55, 60, 130) | **Yes, loaded (12-04)** | All 15,036 hourly reports parsed with pdfplumber, row for row the same as the PDFKit read (PDFKit wrong on 20). Loaded with the 9,199 reports the quarter-hour pull added: 24,235 reports, 2,014,938 rows; 99.26% of listings matched (99.0% worst season); every header time inside its file's slot |
| Basketball-Reference transactions (11, 54, 56, 57) | After two fixes | Trades 98.9%; suspensions 99.2% |
| Basketball-Reference salaries, drafts (12, 14, 81) | Yes | 97.6% of salaried players matched; 15 of 15 first picks right |
| RAPTOR (16) | Yes | 99.5% of player-seasons matched |
| College pages (23, 44) | Yes | 763 of 763 pages parse (3 of 766 drafted college players have no college link) |

## 1. Play-by-play and stints (idea 1 and the 25 ideas built on it)

2,190 games pulled so far: 2010-11 (1,311), 2011-12 (765) and 15 games each of 2016-17, 2019-20,
2020-21, 2025-26 and 2026-27. Each column is the share of cells that match the NBA's box score exactly.

| Season | Games | Skipped | Stints = final score | Team stats | Player stats | Assists | Plus-minus |
|---|---|---|---|---|---|---|---|
| 2010-11 | 1,311 | 6 | 100% | 100% | 100% | 99.93% | 99.96% |
| 2011-12 | 765 | 3 | 100% | 100% | 99.999% | 99.86% | 99.94% |
| 2016-17 | 15 | 0 | 100% | 99.58% | 99.94% | 99.69% | 99.37% |
| 2019-20 | 15 | 0 | 100% | 100% | 100% | 99.68% | 100% |
| 2020-21 | 15 | 0 | 100% | 100% | 100% | 99.38% | 100% |
| 2025-26 | 15 | 0 | 100% | 100% | 100% | 100% | 98.73% |
| 2026-27 | 15 | 0 | 100% | 100% | 100% | 99.71% | 99.42% |

Team stats are FGA, threes attempted and made, free throws attempted and made, offensive rebounds,
turnovers and points per team-game. Player stats are points, rebounds, turnovers, FGA and FTA per
player-game. Player minutes are within 0.5 of the box score (the box score rounds).

**What is left, and why.**

- **Skipped games (9):** seven 2010-12 games whose rotations are broken at the source (fewer or
  more than five a side for the whole game), one with an empty rotation and one with a team's rows
  out of order.
- **Team stats:** one cell. In 0021601219 the play-by-play's own rebound counter says 11 offensive
  rebounds and the box score says 10.
- **Plus-minus:** six games of 2,078. The feed logs a substitution before the foul it followed, so
  the order alone cannot place the free throws.
- **Assists:** an assister written only with his first initials when two teammates share them.

**Possessions** run 1.6 a team-game above the NBA's (correlation 0.94). This is a matter of
definition: we use the formula FGA + 0.44 FTA − OREB + TOV, while the NBA counts possessions from
the play-by-play. No function reads the NBA's figure.

**On-court points scored** per player-game match the NBA's offensive rating × possessions / 100
within a point for 99.7% of 45,196 player-games (correlation 1.0000). Points allowed show a wider
spread (52% within a point) only because the NBA's defensive rating uses defensive possessions,
which the warehouse does not have. Points scored and plus-minus both tie, so points allowed tie too.

**Is the substitution rule settled?** Variants were compared on a sample, then season by season:

- The current rule matches the NBA's plus-minus at 99.98-100% in 2010-12, 2019-20 and 2020-21.
- The alternative (a foul logged after a substitution goes to the new lineup) is 1.1-1.3 points
  worse in every season but 2025-26.
- The later seasons have 15 games each so far; recheck when the pull reaches them.

## 2. The research functions on real data

**Leakage.** On real stints cut at 2011-01-15, each of these returned exactly the same output with
and without the later games:

- `rapm`, `on_off`, `pair_ratings`, `lineup_history` and `with_without`;
- `former_team` (2017-19 appearances) and `trade_limbo` (2018-19 transactions);
- `latest_before`: no row it kept was published after tip-off minus an hour.

**RAPM, 2010-11** (3,000+ possessions):

- Top: Nowitzki, Ginóbili, Garnett, Bosh, Collison, Paul, Pierce, Wallace, Howard and Chandler.
- Bottom: Bell, Vujačić, Sessions, Hinrich and Hickson.
- This is the list public RAPM of that season gives.

**The warehouse-only modules.** The same cut-at-a-date check ran on real warehouse tables
(2017-2019, cut at 2019-01-15). Each function below returned exactly the same values for every
earlier game:

- `team_ratings`: `pre_game_mean`, `elo_variant`, `offense_defense_ratings`, `glicko2_ratings`
  and `series_state`;
- `availability`: `minutes_last_days`, `minutes_trend` and `games_missed_to_date`;
- `ratings`: `rolling_rating`, and `kalman_rates` given priors;
- `props`: `development_slope`, `situational_effect` and `allowed_by_archetype`.

`kalman_rates` without priors took its starting rate from the whole frame, so later games changed
earlier rates. The docstring warned of this, but it was the default, so priors are now required.

**Garbage time** is 5.5-9.1% of minutes per season. No stint was flagged in a game within 10 points
or outside the fourth quarter.

**In-game win probability** (idea 66) was overconfident:

- Teams given under 10% won 6.1% of the time; teams given over 90% won 93.9%.
- The full-game SD of the margin walk had been set to the final-margin SD (13.0; 13.6 over
  2011-2018), but leads shrink in-game more often than such a walk allows.
- Fitted to in-game results, Brier is flat over SD 16-18 (2011-12: 0.1648-0.1649 against 0.1662 at
  13), and at 18 the tails are calibrated (3.0% predicted, 3.0% won). The constant is now 17.
- The choice used the 2010-11 and 2011-12 stints. The tail printout pooled every pulled game,
  about 75 of them from the 2019-2025 confirmation seasons. That is a small, disclosed look at the
  confirmation window for a research constant nothing has been scored with.

## 3. Official injury reports (ideas 3, 46, 48, 55, 60, 130): parsed, verified and loaded

This section is checked on the whole archive: 15,036 reports from 2020-21 to 2 December 2026
(625 to 2,818 a season; 2026-27 to date has 534), 1.07 million player listings, read with macOS
PDFKit, then all 15,036 again with `pdfplumber`, which the loader uses (`--parse`, 12-03: no
file failed). The two reads give the same rows. Both have 1,197,436 rows in 14,958 reports, with
the same header time on every report. The other 78 reports are All-Star Saturdays and Sundays,
whose rows are dropped by design. Every row has the same game, team, player and status, except
20 `NOT YET SUBMITTED` rows in 18 reports. There PDFKit is wrong: on a late home game at the foot
of a page it ran both team names into one line, so the parser listed the other team twice;
pdfplumber names both teams and repeats no row. Reasons are identical in all but 1,023 rows, which
differ only in spaces; pdfplumber has the extra space every time, nearly always rightly
(`Concussion Protocol`, where PDFKit ran the words together; once `Non- Covid` at a line break).

pdfplumber first had to be made to read the layout. By default it merged words (`RightKnee`), and
it read 12 of 20 sample files (every one in the sample from May 2023 on) as no rows: a reason that
wraps is centred on its row, so its first line sits above the player's name. `extract_lines` now
splits words at 1.5-point gaps, and `layout_lines` gives each word to the row whose status word is
nearest, within 20 points: a three-line reason reaches 14 points either side, and rows are at
least 22 apart. The title, headings and page numbers are kept apart by their text, and later
pages, which print no headings, use the first page's columns. A first full parse with a 12-point
reach gave the first line of 1,450 three-line reasons to the row above; the second parse has none.

- **Parsing:** rows equal status lines plus not-submitted teams in every report. Header dates and
  hours are consistent, and every team sits in its matchup.
- **Player matching:** 97.6% of listings match an NBA id (97.9% before 2026-27; 99.1% in 2020-21,
  which was 96.2% before the fix). By season, 97.4% (2022-23) to 99.1% (2020-21), and 89.8% in
  2026-27 so far. The rest are 58 players outside G League assignments, plus G League assignees:
  - 40 never appear in any box score we hold: two-way, stashed and this season's rookies yet to play
    (Izaiyah Nelson, Thomas Sorber, Jayden Quaintance in 2026-27).
  - 18 appear in a later season but in none of the season and the two before it: rookies hurt all
    season (Chet Holmgren, E.J. Liddell and Collin Gillespie in 2022-23, 1,281, 1,273 and 1,322
    listings) and veterans back after three seasons away (Mario Chalmers).
  - Nicknames are now rare (Nicolas Claxton, Kenyon Martin Jr.: 16 listings in 2022-23).

  The hurt-all-season rookies are the gap that matters. They are the players the report exists
  for, and idea 44 prices them by draft slot. No table in the warehouse lists a player before his
  first game (`bronze.nba_player_bio` has only players who played). Since this check,
  `load_team_rosters` loads the team rosters (`CommonTeamRoster`: 510 saved, 30 a season, 8,274
  rows), and `load_injury_reports` matches the players with no game against them. With the
  loader's own name matching, **99.3% of listings match** (2020-21 99.2%, 2021-22 99.1%,
  2022-23 99.97%, 2023-24 99.4%, 2024-25 99.3%, 2025-26 98.7%, 2026-27 99.6%). The 40 players
  left are two-thirds G League assignees, mostly two-way players gone before the season's last
  roster (Chris Smith, Tamar Bates). Checked on the raw rosters; recheck once the table is
  loaded.
- **Schedule:** 99.4% of report games are in the schedule (97.1% in 2020-21, 99.2-100% after). All 59
  others were postponed and played on a later date: COVID in 2020-21 and December 2021, and the Los
  Angeles fires in January 2025.
- **Time safety:** `latest_before` keeps 77,362 (date, team, player) rows, and none was published
  later than one hour before tip-off.
- **Outcomes,** by the last status published by tip-off minus one hour:

  | Status | Listings | Appeared | By season |
  |---|---|---|---|
  | Out | 57,703 | 0.09% | 0.03-0.18% |
  | Doubtful | 995 | 1.9% | 0-3.9% |
  | Questionable | 7,514 | 52.6% | 48.9-58.0% |
  | Probable | 2,689 | 91.5% | 85.5-94.7% |
  | Available | 7,413 | 81.7% | 77.9-87.3% |

  The Out-but-played cases include "Not With Team", a G League assignment that ended that day, and
  health-and-safety protocols that cleared. "Appeared" means played minutes, so a player listed
  Available (71% of them cleared from an injury or illness) and left on the bench counts as not
  appearing.
- **Idea 60 (how much "who appeared" flatters the backtest):** on 236,473 rotation player-games,
  the report one hour before tip-off guessed wrong (P(plays) on the wrong side of 0.5) for 2.2%.
  Its P(plays), from the designation rates, has a Brier score of 0.0138 on appearing; using who
  appeared scores 0.
- **Injury classes:** 22% of reasons are G League assignments; then knee 14%, ankle 11%, foot 8%.

## 4. Shot zones, officials, attendance, TV and halves (ideas 20, 21, 63, 64, 67, 69, 70, 140)

On 5,232 team-games of saved detail:

- **Shot zones.** The zones sum to the box score's FGA and FGM in every team-game, and corner plus
  above-the-break threes to its 3PA and 3PM. The shares are plausible: rim 30%, short mid 21%,
  long mid 26% and threes 23% in these mostly 2010-12 games, with corners 28% of threes. A team's
  defensive profile equals its opponent's offence.
- **Officials.** Three per game, except five games with four. No official id carries two names.
- **Attendance.** Present in every game. It is 0 in 2020-21 empty arenas and in a few 2016-17 and
  2019-20 games. Attendance share has a median of 0.95; 11 of 2,564 exceed 1.05, early in an
  arena's history, while its learned capacity is still low.
- **National TV.** 19-53% of games per season, on the national networks.
- **Period scores.** They add up to the final score of every team-game.
- **Leakage.** `official_tendencies`, `attendance_share`, `arena_home_edge` and `pre_game` are
  unchanged by later games.

## 5. Basketball-Reference, RAPTOR and college pages

- **Character set.** The sites send no charset, so `requests` decoded the pages as ISO-8859-1 and
  every accented name was saved garbled (`GinÃ³bili`), in 866 of 1,178 pages. `read_page` now
  undoes this exactly, and the fetcher decodes UTF-8 from now on.
- **Names to NBA ids.** 97.6% of salaried player-seasons match. Transactions match 84.9%; their
  subjects include G League, two-way and draft-rights players who never play an NBA game.
- **Suspensions (54).** 97 suspensions with an NBA id cover 395 (player, game) pairs. The player
  appeared in 3, all from Ja Morant's 2023 suspension, which was counted back from games he had
  already missed. Suspensions announced on a game day cover that night's game (37 pairs, none
  played), so a pre-game feature must check the announcement time.
- **Trades (11, 56).** The parser gave every player in a trade paragraph the same direction and
  counted players named only as future picks. Only 33% of traded players next played for the
  "receiving" team. Trades are now read clause by clause. Of 1,380 traded players with no later move
  before their next game, 98.9% next play for the receiving team. The rest are draft-night chains
  and moves recorded on another season's page.
- **Drafts (14, 81).** The first pick of each draft from 2011 to 2025 is right. The 2026 draft's
  (AJ Dybantsa) is beyond what could be checked here. The draft after season N is `NBA_<N+1>`, which
  is the year `lottery_era` takes.
- **RAPTOR (16).** 99.5% of 6,086 player-seasons from 2010 on match an NBA id (99.7% of minutes).
  The rest are renamed players (Enes Kanter) and shared names.
- **College (23, 44).** The pull finished: 763 of 766 drafted college players have a page (3 have no
  college link on their Basketball-Reference page). All 763 parse into seasons with finite per-40
  rates. For example, Quincy Acy's 2010-12 Baylor rows read as the site shows them.

## 6. Fixes made

| File | Fix | Before → after |
|---|---|---|
| `src/nba/game_detail_parse.py` | A blank `Free Throw 2 of 2` that repeats the next row is dropped (it is not a miss); the initialed name (`player_name_i`) and the rotation's first and last names kept | FTA off in 1 game; assists |
| `src/features/stints.py` | A play at a substitution's time counts for the lineup before it, a play after a period's start for the new one (replaces "after a substitution, the new lineup") | plus-minus 34% → 99.9% |
| `src/features/stints.py` | A game with any stint not five a side is skipped, with a warning | 7 broken games no longer rated |
| `src/research/stint_ratings.py` | `player_events`: team plays excluded; people with only replay reviews, ejections or technical fouls dropped; points from the shooter's `(N PTS)` tally (the score can move a row late); assisters matched by feed, rotation and play-opening names in turn | team ids 3,206 → 0; assists 98.7% → 99.95% |
| `src/research/stint_ratings.py` | `GAME_MARGIN_SD` 13 → 17, fitted to in-game results | overconfident tails calibrated |
| `src/bbref/fetch_bbref.py` | `read_page` repairs the ISO-8859-1 misreading; the fetcher decodes UTF-8 | 866 pages' names |
| `src/bbref/parse_bbref.py` | Trades read clause by clause, with direction and multi-team trades; players named for picks left out | 33% → 98.9% |
| `src/nba/load_injury_reports.py` | Players matched against the season and the two before it | 96.2% → 99.1% (2020-21) |
| `src/research/ratings.py` | `kalman_rates` requires priors (from earlier seasons) | a default that read later games |

Each fix but the margin-SD constant has a test, built from the real case where one exists (all tests pass; mypy and ruff are clean). The duplicate free-throw guard also requires the same game time.

## 7. Coverage by module

| Module | Ideas | Tied to raw data | Leakage on real data | Not run, and why |
|---|---|---|---|---|
| `features.stints`, `nba.game_detail_parse` | 1, 2 | Yes (§1) | n/a (one game at a time) | later seasons: 15 games each so far |
| `research.stint_ratings` | 26-30, 39-41, 61, 65, 66, 68, 80, 85, 136, 152, 156, 157 | Player events, on-court points, RAPM leaders, win probability, garbage time | rapm, on_off, pair_ratings, lineup_history, with_without | `box_prior`, `blend_with_elo`, `preseason_prior`, `available_lineup_rating`: fitted combinations of checked parts, not run separately |
| `research.game_detail_features` | 20, 21, 63, 64, 67, 69, 70, 122, 126, 140, 142, 146, 147 | §4 | 4 dated functions | `start_share`: starters tie (5 a side) but not run through it; 126, 146, 147 are formulas |
| `nba.injury_report_parse`, `nba.load_injury_reports`, `research.injury_features` | 3, 46, 48, 55, 60, 130 | Parsed with pdfplumber and matched to PDFKit row for row, all 15,036 reports (§3) | `latest_before` | matching on the loaded table |
| `bbref.*`, `research.bbref_features` | 11, 12, 14, 23, 44, 54, 56, 57, 81, 160 | §5 | `trade_limbo`, `former_team` | `short_contract_share`, `RookiePrior.fit`: need an id map (the college pages are all in) |
| `research.raptor` | 16 | §5 | n/a | — |
| `research.team_ratings` | 62, 73, 74, 77-79, 82, 83, 120 | n/a (built on warehouse tables already validated) | 5 functions (§2) | `playoff_leverage` (a simulation), the two indexes (formulas) |
| `research.availability` | 33-37, 42, 49, 52, 53, 58, 59 | n/a | 3 functions | the rest need `gold.team_availability`'s pool rows and the injury table |
| `research.ratings` | 31, 32, 38, 43, 45 | n/a | 2 functions | `aging_curve`, `star_power_strength`: season-level |
| `research.props` | 131, 149-151, 155, 164, 166, 170, 172 | n/a | 3 functions | distributions and simulations: no dates |
| `research.model_structure`, `protocol`, `betting` | 87-104, 110, 112, 115-117, 180, 186, 191, 195, 197, 200 | n/a | not run | model and protocol tools on training frames; unit tests use synthetic data |
| `research.season_detail_features` | 5, 7-10, 13, 22, 24, 25, 71, 72, 127, 138, 139, 143-145, 158 | No data yet | — | the season-dashboard pull has not run |

## 8. Not verified, and what would verify it

- **Plus-minus attribution** (12-04, examined, left as is): the full tie-out leaves 2.9% of
  2017-18 player-games and 1.7-1.8% of 2024-25 to 2026-27 off the box score's plus-minus. In
  2017-18, 64 of the 145 games with a miss are the box score's own (the stints equal the
  rotation feed's point differential for every player). From 2024-25 the box credits plays
  logged after a substitution at the same instant to the incoming lineup (a free throw by its
  foul's position), though the play log's ordering is the same in every season. Scored on all
  17 seasons, that rule wins 2024-25 on (99.1-99.2%) and loses 0.9-1.4 points in each earlier
  season (98.50% pooled vs 99.37%), so the stints keep one rule. Totals are exact; stint-level
  ratings (RAPM, on/off) carry a ±1 difference in about 1.7% of recent player-games.
- **Five empty responses** at the source (rotations of 0021000384 and 0021400968, summaries of
  0022500259-61), refetched 12-04 and still empty.
- **Ideas 18, 19 and 51** (projected lineups, depth charts, a late-news feed) need sources that were
  not approved, so they have no function.
- **Scoring.** These checks show the inputs are right; none of the 115 built ideas has been scored
  under the walk-forward protocol.
