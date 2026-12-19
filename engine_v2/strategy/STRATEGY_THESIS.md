# Strategy Thesis — the living copy

> **Canonical** for the trading strategy the engine executes (Week 9 Part 2 onward). The user's strategy in the user's
> words (§1–§10), corrected IN PLACE as questions resolve — every change logged in Appendix E (date, §, what, who
> decided). The original paste, verbatim and never edited: `inputs/thesis_20261109_original.md`. The standing rules for
> the build: `BUILD_REMINDERS.md` (this folder). The user: "Some things will be intentionally kept vague for us to dive
> into more details when we get there" — a vague part is filled in its focused session, not guessed.
>
> Appendices (Claude's, the engineering side): **A** where each thesis term meets the engine today · **B** open
> questions · **C** the hypotheses to backtest · **D** proposed practices (to confirm) · **E** changelog.


## 1. Zone Strategies

Up to now, it should be apparent that our general strategy revolves around defining zones in the MS where we expect a high chance the price will retrace to and then rebound. Around those zones are where we execute our entry trades, and we define each type of strategy based on the zones we enter from: 
- BOS bounce: when price bounces from an active BOS zone
- POI bounce: when price bounces from an active POI zone
- Prev BOS bounce (immediately post reversal only, within active cycle): when price bounces from the last BOS zone of the prior structure. But the bounce is now in the reversed direction & the previous inner and outer now flip (buy/sell also flipped)

These are the simplest strategies we will look to execute. Each is similar in that we look for the price to retrace back close to or into one of these zones on a single TF structure. Then depending on additional signals and conditions, we make decisions to set entries / orders where we expect price to bounce and rebound in the MS direction (e.g. BOS & POI are both confluence with MS zones). We haven’t talked about the Prev BOS as a zone for entry quite yet, but the concept would not be too different from BOS & POI bounce. 

There are 3 more strategies that combine 2 of the above strategies together and are more complex:
- BOS + POI double bounce
- POI double bounce
- Prev BOS + POI double bounce

These are strategies that combine 2 TF structures (likely 1H + 5M, but TBD), where we look for a first zone bounce (BOS / POI / Prev BOS) on a higher TF structure, then after the higher TF bounce, we look for another retracement in a lower TF for the price to bounce again from the lower TF POI. Thus, this combines 2 zone bounces and 2 TFs, making it more complex. However, theoretically these strategies could result in higher accuracy and risk reward ratio due to essentially entering on a 2nd lower TF bounce that reaffirms the higher TF price movement. On the other hand, due to more specific requirements for entry, the number of trades based on these strategies will also be much fewer. We will hammer down the 2 basic strategies BOS & POI bounce first before moving onto the other ones. 


## 2. Entries / Order Types

Now let’s get more into how we make entries using these 2 strategies. Fundamentally, at its simplest form, the decision to enter or not (yes/no) at/near a zone comes down to whether we believe the price will move in our take profit/trade direction. But real trading decisions are not that simple: the price could continue to drop significantly after entry before eventually moving in the expected direction. At that point, although your prediction of price movement was correct in the long run, you may have already hit your stop loss, resulting in a losing trade. Ultimately entries are also only part of the win/loss equation. We can control for certain factors such as entry price, stop-loss, and take profit at entry. However, once we are in a trade, we also need additional processes to fully execute our strategy and maximize our win-loss rate and risk/return ratio (covered later on). 

It’s worth mentioning that all orders we create will be limit orders. In some cases, the orders may mimic a market order, but the actual orders we set will always have a limit price. Now I want to go back and rehash the types of entries we would make that I mentioned previously with some additional details:

1. Await entry price pattern confirmation entry: enter only after we see confirmed entry candle/price pattern. We set a limit order immediately after getting confirmation. The limit price we set will generally be close to / around the close & open of the last candle of the entry price confirmation pattern. We expect these orders to fill fairly soon after setting the order given their close proximity in distance to the current price when the orders are set. Therefore, these are the orders that would somewhat mimic market orders, but still with a limit price.

2. Set and forget entry: these orders do not require any entry price pattern confirmation, and can be set as limit orders in advance, before price reaches the order price: drafted from the moment the zone becomes active, then locked and placed when the zone's entry window opens (§8.2). For these, we don’t expect immediate fill and would wait for price to approach & trigger. 

Next we will cover the indicators that will help us make decisions & considerations for entry. Many of the indicators are not hard requirements for entering a trade. They are meant to be additive and provide higher confidence for entry and indicate opportunities where price is more likely to move in the direction than others. 


## 3. Zone Strength

Here’s the flow so far in getting to making an entry decision: 
MS analysis → define key zones (KL & POI) → first sd side proximity trigger (this may sometimes happen simultaneously with zone definition/activation given proximity could also trigger CTS confirmed)

When proximity is triggered, we come to our first decision, which is which type of entry do we set between the 2 (if any). That determination rests on zone strength. A strong zone does not require any entry price pattern confirmation for us to set an order ahead of time. However, a weaker zone would require us to see additional price patterns to confirm a good opportunity for entry. In theory, we could also forgo set and forget trades completely, and always wait for entry price pattern confirmation. The trade-off could be potentially missed opportunity vs. higher accuracy. These assumptions can all be further tested in the future. For now, given that set & forget entries are much simpler than entries requiring confirmation, we will more so focus on discussing type 2 entries. Even if we just stick to type 2 entries, zone strength ultimately still matter in terms of providing higher confidence for entry (in theory). Entry price pattern confirmation simply further adds to that confidence (again in theory). 

Now when we say a zone is “strong”, what does that mean specifically? In simplest terms, it means the zone covers an important area of interest where the price is unlikely to retrace past or break in the non-sd direction. So entry here gives higher confidence for the price to rebound in the sd direction. On the other end, a weak zone is one where price has a higher chance of breaking past in the non-sd direction. An entry here thus has lower confidence. Each type of zone has their own indicators of strength. We’ve already discussed some for POI zones when we defined the IC search process. 

For KL zones some indicators of strength are:
1. Base pattern: different base patterns have different strengths (this is similar to how Institutional Patterns have different strengths for IC of POI)
2. Strength of imbalance after base: will define
3. Freshness of Zone: price has not previously already retraced close to the zone / broken the zone (non broken zone is one of the few required conditions for entry). These are two separate definitions: **unbroken** — a hard entry requirement; a zone is broken when an M15 candle closes strictly beyond its outer edge, and a broken zone takes no new order, its unfilled order is cancelled and its entry window closes for good (§8.2); and **untouched** — price has not retraced close to the zone since it formed, a graded strength factor defined with zone strength (Part 2d). 
4. Momentum/angle of pullback wave & initial wave that meet and form the BOS: will define

Amongst these, 2-3 also apply to POI zones. What we have already defined in IC search is effectively POI zone’s base pattern strength (since the IC forms the base of the zone). 

So for POI zones, strength indicators are:
1. Base/IC strength: already previously defined
2. Strength of imbalance after IC
3. Freshness of Zone

That covers a brief overview of zone strength sufficient for this thesis doc. More details will be discussed in the future. For now, just keep in mind again that although zone strengths can be used by themselves to decide on set & forget entries, they can still factor into determination of entries in general, including ones where we would wait for confirmation. 


## 4. WVMI

WVMI is another indicator that we’ve been building up to now as a way to help us determine whether the likelihood of rebound is strong based on the most recent breakout momentum and pullback momentum of the zone of interest. 

Specifically for BOS zones, we look for increasing breakout momentum (>1; >1.2 even more preferable), and decrease / flat pullback momentum (<=1, <=0.8 even more preferable). Higher breakout momentum further indicates strength of the breakout wave & strength of the BOS zone, coupled with weak pullback momentum toward the zone indicates high probability of rebound and continuation from BOS zone toward the next CTS established. So when we see this WVMI pattern, it gives higher confidence for entry at BOS zones for BOS bounce strategy.

Now for POI zones, the preferred indicator is actually the opposite. We want to see decreasing/flat breakout momentum (<=1, <=0.8 more pref) which indicates lack of liquidity for the market trend to continue in sd, then increasing pullback momentum (>1, >1.2 more pref) toward the POI zone that would indicate institutional manipulation driving the retracement to acquire liquidity so price can rebound and continue toward sd direction. When price is near / in the POI zone, and we see this type of WVMI pattern, it gives additional confidence for entry for POI bounce strategy. 

One last note on WVMI is that in theory, it is not really that necessary when trading forex. It’s something that would factor much more into trading other assets. Recall that our overall strategy, although will be used for forex, can apply to any type of asset where we have the opportunity to both long and short. And so, although in theory we don’t need it for forex, I would still like to include it and test its validity. 


## 5. Entry Candle / Price Confirmation Pattern

This is the final piece of indicator that provides confidence to immediately enter after the pattern is confirmed. These specific candle / price patterns that occur when / after price retraces back toward / into our zones provide immediately signal that now/soon is a good entry opportunity. These we have not fully discussed yet, but the pattern names are:

1. Engulfing
2. Morning/Evening star
3. Tweezer bottom / top
4. Mopping 
5. Double/triple bottom 
6. Single large candle (almost always with volume) - there are multiple variants of this

While 1-4 are simpler 2-5 candle patterns, 5 is more complex and could involve many more candles and be somewhat discretionary to define. In addition to seeing these patterns, when some of them are further combined with volume, and certain specific volume pattern / sequences, they further add strength to these entry price confirmation patterns and confidence for entry. 6 is one we must always use in conjunction with volume, whereas the other ones volume isn’t as important, but certainly adds additional confidence. All of these are applicable to both BOS & POI zones. Lastly, each entry price confirmation pattern should have a direction attached to it (buy/sell). It is not enough to simply see a confirmed pattern, but the confirmed pattern’s direction must match the zone’s direction to signal entry. 

For POI zones specifically, there is a separate price pattern related indicator for confidence / strength to make entry: The shape / angle of retracement into / toward POI zone after CTS. Again this will help indicate whether the price will likely continue to move past the zone or rebound from the zone. We will define in more detail what kinds of price retracement shapes are preferable to others. This, although being a price pattern indicator, isn’t like the 6 mentioned above where their confirmation can trigger immediate entry orders set.


## 6. Entry Orders

Thus zone strength, WVMI, and candle / entry price pattern confirmation provide us indications on when entries would have high confidence of succeeding. The next part is how we set the entry orders. As previously mentioned, all our entry orders will be limit orders. The relevant data / parameters that should be attached to each entry order include: 

1. Direction: long/short
2. Entry_meta: {strategy name; e.g. BOS bounce} | {entry type} & confirmation pattern if await confirmation entry
3. Entry zone_meta: zone type(s), zone idx, zone strength factors 
4. WVMI
5. Entry price: limit order price
6. Take profit (optional)
7. Stop loss (optional)

Although 6-7 are optional in most trading platforms, in our in-house engine, we will always make entries with both. 

### 6.1 Entry Price

When focusing just on trades that require entry price pattern confirmation, the entry price will be set depending on the price pattern we see. In many cases, the entry price will be set close to the close of the last candle of the entry price confirmation pattern and potentially close to the zone in question. 

When it comes to set & forget trades, the entry price will be typically set close to the inner of the zone in question (slightly outside of the inner). 

### 6.2 Risk-Reward Ratio & Take Profit / Stop Loss

Setting the optimal stop loss & take profit are much more complex decisions to make with widespread downstream impact. The optimizations that we could do around here are numerous to say the least. As previously mentioned, entry decisions are not generally tied to many required conditions. Most times, we judge based on whether we have high confidence or not. However, one required condition for entry for all of our strategies is that the initial risk/reward ratio must be ≥ 1:x (hence why stop loss and take profit are always require for orders). For now the x will be set to 3, meaning for every trade our distance from entry to take profit must be at least 3 times the distance from our entry to stop loss. Below will be general reference points & guidelines for setting stop loss and take profit. Each trade will be a case by case scenario, and may require some discretionary judgement. But regardless, those references should generally be followed. If in order to fulfill the required risk rewards ratio, our stop loss & take profit would deviate too far from acceptable general reference point(s), OR to put another way, if reasonable stop loss & take profits based on references cannot meet the 1:3 ratio, then we will skip the entry (even if other indicators give us high confidence). This is a crucial condition that ensures we maintain a certain level of profitability, and enables us to be more lenient on accuracy to allow for more trades. Of course, in the long run, this parameter can be adjusted when we optimize our engine. 

Take profit will typically be simpler to define. The general guidance for take profit candidates are around areas of past and/or active zones of the opposite direction of the entry. We can choose from the closest (by price distance) such current/past zones (lowest take profit distance) down to further & more historical zones (higher take profit distance). Both sub and parent zones can be used as general take profit regions (but parent TF may be more preferable, tbd). The take profit reference zone of an order must be of the same or a higher TF than the zone the order is made on: an order on a parent (H1) zone takes a parent-TF reference zone; an order on a sub (M15) zone takes a sub- or parent-TF one. The full stop loss & take profit logic is still to be specified (Appendix B, "The stop-loss / take-profit spec"). Lastly, the way we set take profit will be the same for both set & forget and await confirmation orders. We will dive into the specifics in more detail and where we would also add discretionary components. 

Setting the stop loss will generally be more rigorous and important than the take profit. A large stop loss distance means higher risk and higher take profit required to enter a trade (to meet the 3:1 risk-reward ratio). A small stop loss distance means stop loss could be easily triggered. 

For set & forget orders, the general guidance for stop losses would be slightly outside the outer of the zone the price is bouncing from. This means set & forget orders stop loss distance will typically be slightly larger than the zone size. However, adjustments will need to be made when the zone size is too large or small. 

For await confirmation orders, the outer zones will often also serve as a reference point for stop losses. However, since we are setting the entry price likely close to the close price of the entry price confirmation pattern, that entry price could be located anywhere from far from the zone inner to within the zone itself. Therefore, depending on where the entry price confirmation pattern closes along with the zone size, await confirmation orders may often require even more adjustments than set & forget orders. E.g. when zone size is large, we may set the stop loss to recent low and inside the zone. In other cases, when the zone size is small, we may set the stop loss further outside the outer of the zone. 

In general, there may not always be a one size fits all way to set stop losses, thus potentially also requiring discretionary aspects. Furthermore, because of the 3x RR ratio requirement, take profits & stop losses must take consideration toward each other in the optimization problem to maximize accuracy and returns. In certain scenarios, we may need to anchor stop loss (within a certain range) and adjust take profit to see what makes sense while in other cases we may have limited options / range for take profit, and must adjust stop loss to fulfill our RR requirement. Each case may be unique and require different solutions. 


## 7. When Active in Trade

Once we have entered a trade, we will need to manage the active trade and make decisions around:

If we should update the stop loss
If we should update the take profit 
If we should exit
- If so, what portion of the trade?

Ultimately, the idea is that once we’ve entered a trade, our processes do not stop there. We need systems to continuously monitor the active trade(s) to strategically update take profits & stop losses, as well exit early when price approaches risky zones and/or there are signals that indicate price will not continue to move in our trade direction and may reverse soon, to protect our profits. These factors will all come into play when we optimize our engine, the algo accuracy, risk/reward, and total returns. We will use our existing MS elements as well as a new post entry / active trade MS to provide us signals needed to make these decisions. 


## 8. Multi TF & Third TF (5M)

The last key component of our engine that ties everything together is the multi TF infra & framework we’ve built so far. We will use 3 different TFs to run our strategy and make trades. So far I’ve only discussed 2 TF framework, and now I will introduce the 3rd TF. Here’s how these 3 TFs work together (FYI, I may or may not choose to rename certain concepts here as well in terms of multi TF)

Main / parent TF: The parent TF establishes the big picture structure, defining Key Levels (KL) of interest (BOS/CTS) that change the big picture structure or form new cycles when broken. Furthermore, this TF also establishes proximity triggers that initiate subordinate TF MS builds.

Subordinate TF: Despite the name “subordinate”, the Sub TFs is actually the primary TF we operate in for trading. This is why much of our focus on charting has been on the subordinate charts and why we chose to overlay parent chart elements onto sub rather than the other way around. And though we currently have confluence & counter lens separation from a chart visualization perspective, in a live trading scenario, we are able to make decisions across multiple active sub & parent structures simultaneously using our pooled sub structures & lifecycle management systems. With our BOS & POI bounce strategies, it also means that every active POI & BOS zones on both parent & sub TF are potential entry zones at any given time, depending on how price moves (more details to follow). This includes the sub structures that run against the parent's direction (counter-trend trades, usually the pullback into a parent zone): every trade is tagged WITH or AGAINST the parent trend at the moment its order locks, so a backtest reports both. CTS zones are not entry zones (they are take-profit / risky-zone references).

Entry / Active Trade TF: To start with, let’s use 5M, since parent/main and sub are 1H and 15M. It is important to note that the entry / active trade TF must always be of a TF equal to or lower than the sub TF. Like parent and sub, this should be interchangeable down the line if we choose to use different TFs for any of the structures (and also zone bounce strategies). As the name suggests, the purpose of the lowest TF candle data processing is 2 fold:

1. For making entry decisions, specifically opening the “entry window”, and starting the search/wait for entry price confirmation patterns
2. Manage trade decisions of each trade that’s active via MS analysis

One unique aspect (and somewhat simplification) of the entry / active trade TF is that in general we will always only be operating in live / realtime since entry & trade decisions are always made in live / realtime. Thus, retroactive and overwrites generally have no place in this TF. 

### 8.1 Entry Price Confirmation Patterns (the lowest TF's purpose 1)
The aforementioned entry candle / price confirmation patterns will be built on this TF, which is the reason we’ve delayed discussing those till now. A triggering condition will initiate the search / wait for the confirmation pattern on the lowest TF. We will call this new trigger “zone entry proximity trigger”, or just “entry proximity trigger”. Entry proximity will trigger when the subordinate structure moves within proximity to any active sub and/or parent zones. This trigger opens the “entry window” of a particular zone in question. After the window opens, we start looking for the entry price confirmation candle patterns in the lowest TF for signals to entry. Unlike sd & opp_sd zones proximity triggers, where each trigger is attached to a particular side of the MS cycle and the triggers happen when price approaches the closest zone on each side, entry proximity triggers are attached to a specific zone. This makes it so that every zone has a “potential” entry window, and every zone’s entry window opening is dictated by its own entry proximity trigger. There is no alternating logic, nor any gap threshold rule to allow triggering. Once a window is already open, then additional triggers are meaningless, and only triggers while the window is closed need to be logged and processed. Finally, the thresholds for entry proximity generally must be <= thresholds used for sd & opp_sd zones proximity triggers (to avoid conflicts). The baseline: entry proximity is tested on the sub TF's (M15) candles — a candle's wick (its low for a buy zone, its high for a sell zone) within the zone's own TF proximity distance of the zone's inner: 8 pips for a parent (H1) zone, 5 pips for a sub (M15) zone, i.e. the same distances as the sd & opp_sd proximity triggers of that TF (the maximum the "<=" allows); the window opens at that candle's close. 

### 8.2 Entry Window
As the name suggests, entry window defines a particular point in time where we can make an entry for each zone. The window will “open” when entry proximity is triggered. Close will be tbd. Once this window is “closed” or no longer active, we can no longer enter at this particular zone. There may be specific conditions / logic that would reopen a zone’s entry window after it is closed and other logic that would close the entry window permanently and not allow reopening (tbd: from proximity trigger to when price gets to within xx% of sub proximity trigger gap; once zone is broken, window is permanently closed → this relates to Zone freshness we mentioned earlier, etc.; broken = an M15 close strictly beyond the zone's outer edge, §3). An "active" zone is one the engine's per-candle zone lifecycle holds active (a KL zone from its confirmation until it ends — next cycle, reversal, same-direction replacement; a POI the same, and also inactive while its imbalance is filled) 

The entry window will work the same for both await confirmation and set & forget trades. For set & forget, the parameters of the trade (entry price, stop loss, take profit, and the RR check) are drafted far in advance — from the moment the zone becomes active, and updated as zones appear and end, each update using only what is known at that candle — and they are locked when the zone's entry window opens; that is also when the order is placed (live: sent to the broker). The trade itself won’t get triggered until the entry window is open. By definition the window will only be open when the price moves within proximity of the zone in question, and so logically, a set & forget trade also would not get triggered without price moving close to the entry price. For trades that await entry price confirmation, we start searching for the entry price confirmation patterns once the entry window is open, and when the pattern is confirmed & window is still open, we set our entry order, looking for short term fill. Once the window is closed permanently, any open unfilled orders attached to a particular zone also gets canceled. If the window is closed but not permanently, any open unfilled order cannot be triggered, but does not get canceled entirely (their fill & entry is in essence simply blocked). 

### 8.3 Active Trade MS (the lowest TF's purpose 2)
A unique thing about the lowest TF data processing is that at the point where entry proximity is triggered, we are not actually starting a new MS run yet. All the entry proximity trigger does is open the entry window and begin the search / wait for entry price confirmation pattern. A new MS run does not begin until we have entered a trade (entry filled). The actual trade entry (fill) would be what triggers each new MS on the lowest TF, and every active trade would have its own lowest TF MS. Thus we will name this new MS the Active Trade MS. The active trade MS will follow a similar flow to our other MS after trigger. Once we enter a trade (the trigger), we will first run a probe on the lowest TF, with an initial starting_idx equal to the idx where we entered the trade (order filled), and the direction equal to the direction of the active trade. The finalized probe will then produce the final starting_idx. 

Some starting Identifier & attribution data for each Active Trade MS (more to add later): 
- zone identifiers of trade 
- structure identifier of entry/trade zone
- trade & entry identifiers 
- at_id or at_sid & cycle_id

#### 8.3.1 Probe & Lifecycle
Because active trade MS happens in live realtime, the same structure cannot be re-triggered by a different triggering event (1:1 mapping between trades and MS). A different trade (even if on the same zone) will always trigger a new and unique active trade structure. Since active trade MS are used to manage active trades, we don’t ever create retroactive structures that overwrite previous active structures since we only deal in the present. However, the same candles can still have multiple active trade structures since at any given point in time, we can be active in multiple trades. These are not overwrites, but rather existing independently and concurrently. This makes active trade struct event logging & lifecycle management simpler than sub structures. 

The lifecycle start_idx of is simply the probe finalized idx (when the final starting_idx becomes known), and the lifecycle end_idx is the end of that particular trade (when the position fully exits). When the trigger happens and the probe starts, even though the struct’s lifecycle has started, its final true starting_idx is actually not known yet until the probe finalizes. Lifecycle management of the active trade MS is unique and different from subs. While subs are attributed to, triggered, and dependent on the parent, active trade structures exist completely independent of any subs and parent and solely attributed to, triggered, and dependent on the active trade. Thus its lifecycle is clamped to the trade rather than another structure, and any parent / sub structures & cycles start & end have no impact on the active trade structure’s lifecycle. 

Here the probe run happens in live realtime while its finalization also happens in live realtime. Therefore, the only time when we may need to retroactively define any part of the active trade MS happens at the very beginning between the final starting_idx and the probe finalized dt (the final starting_idx will be on/after the initial starting_idx probe input, but it won’t be fully finalized until the probe is finalized, and will fall before probe finalized dt & start_idx of the active trade structure). 

It is also possible for this probe to not finalize prior to the trade exiting. If that happens, the probe finalize dt will then be set to the trade exit idx. This also makes it the case that probe finalize dt = start_idx = end_idx, meaning this active trade MS becomes a collapsed structure. This collapsed structure though, not only was never active, but actually never existed because the probe did not finalize naturally via its own logic, which means we never output a final starting_idx. Without that starting_idx, there can be no structure. This differ from sub collapsed structures, which never become active but still exists retroactively due to updated structure overwrite. Active trade structures always only deal in live realtime, and so never being active also equates to never existing. When this happens, it becomes more of a logging requirement to indicate that we entered a trade and started the probe, but the trade did not move in the expected direction, which is what results in the probe not finalizing. 

What makes other probes different is that they start with historical data, and a predetermined initial starting_idx that’s located at a key level extreme and a direction we know the price will for sure go in (since we are doing a lookback). From there, the probe gradually moves the starting_idx away from the extreme. The Active Trade probe’s initial input idx is based on a live idx, and we have no idea whether that idx will be an extreme, or if the price will even move toward the trade direction. If after we enter, the trade does not move in the trade direction and hits our stop loss, we would exit the trade before the probe is finalized. 

The probe reset and finalize logic are both different for the active trade MS probe:
Reset - The probe will reset every time the price makes a new lowest low after entry. The new starting_idx will then be that new lowest low
Finalize - The probe will be finalized: 
1. at the very first CTS-established / BOS confirmed moment where the newly established cycle’s BOS anchor is above the entry price (when direction is +1). That first qualifying BOS anchor will be the final starting_idx where a new MS will start
2. if we reach ⅔ of the way to our take profit from our entry price (set at entry). At this point, if the probe has not finalized yet by condition 1, it will finalize and the current probe’s starting_idx will be the new MS’s final starting_idx. The ⅔ threshold is something we can test & optimize for down the line to maximize risk-reward

### 8.4 Stop Loss Update

As previously mentioned, once we have entered a trade, there are many trade management decisions we need to make, and as the name suggests, the Active Trade MS will be one of the tools that help us do that, specifically updating stop loss. The Active Trade MS will be much simpler than any of the other MS we’ve built so far. The key structure elements we need are the BOS & CTS anchors of each cycle. After we enter a trade, assuming that price does move in the trade direction and probe finalizes, it will form a wave structure similar to all other MS we’ve built so far on the lower TF.

When the new MS begins after probe finalizes, the stop-loss should be moved slightly below BOS_0 if probe ended via 1. If probe ended via 2, the stop loss should be moved to at / slightly above the entry price. For risk management, when we form a BOS beyond the entry price, we move our stop loss to ensure that this will be effectively at worst a roughly neutral trade. Afterwards, each time a new cycle is formed (CTS established), the stop loss should be moved up to slightly below the newly confirmed BOS (anchor). Based on our market structure & cycle theory, when an active BOS is broken, the trend will have reversed on this TF. Therefore, to protect our profits, we will use this active trade structure’s BOS(s) to help update stop loss. Based on the probe logic mentioned above, if neither conditions 1 or 2 are met, then the probe cannot finalize, and the new MS does not start. Again, in the scenario that before the probe can finalize, the price triggers the stop-loss, then the trade will exit and no active trade MS will be formed. 

### 8.5 Take Profit Update

When we are in an active trade, the 2nd decision we need to manage is when and how to update the take profit. For now here are a few different simple strategies we can implement around around take profit rule / update when the price reaches our initial take profit set during entry: 

1. When the price reaches our initial take profit, instead of exiting the trade entirely (this is what would happen typically on trading platforms), we will exit ⅓ of our initial position. Afterwards, we don’t set a new take profit level (remove entirely) and just allow the trade to run. Thus in our internal trading system, the take profit will simply function as a price point where we exit ⅓ of our position. If the price continues to move in the positive return direction past the take profit, we will simply use our existing stop-loss strategy along with other Exit strategies discussed below to manage our trade. 

2. After existing ⅓ of our initial position, instead of removing the take profit entirely, we create a new take profit at an arbitrary level. E.g. if initial take profit is 3x of risk, we could set the next take profit to 6x - 7x risk. When we hit this new take profit, we exit ⅓ more of the original trade and then move take profit to 10x - 12x of original risk. If price hits this level, then we exit the remaining trade. In general these are meant to be additional exits past the point where we exit the initial ⅓ at the first take profit level. Some of these levels can be optimized and or variable dependent on other signals and / or initial take profit levels set during the entry. 

3. Alternatively, instead of arbitrary levels, we could also replace them with other opposite direction zone references (active and historical) that are further in the trade direction than the initial take profit. Some of these may have also been reference candidates for the initial take profit when setting the entry order. These opposite direction zones can also be classified as “risky zones” which will be further discussed below. 

### 8.6 (Quick) Exit

Finally, the last decision we need to manage during active trade is if we should exit a part or all of our position based on specific signals and logic. The main difference between and exiting & profit taking is that we set take profit levels ahead of time to guarantee our profits if price hits those levels in the future, while exits are in the moment decisions to protect our current profits when market trends are likely to reverse. Thus it’s also apt to call these “quick exits” since time is of the essence that we preserve our current profit levels. 

There are 3 different signals and structure elements that we look to help make exit decisions (may add more later): 

1. Candle & volume patterns lowest TF: certain patterns indicate weakening momentum and warrant active monitoring for decisions to quick exit to preserve profits. Some of these patterns will be similar to our entry price confirmation patterns, but as you can imagine in the opposite direction of the trade. These will be the most important signals for exit / pending quick exit. Some of these patterns may require a second pattern to further trigger exit. 
2. WVMI of active trade MS: can be used in tandem with candle & volume patterns to evaluate breakout momentum of the active trade MS in the trade direction. As breakout momentum of the trade decreases, that indicates a weakening in momentum and warrants active monitoring for decisions and additional signals to quick exit. 
3. Risky Zones: After we enter a trade and the probe finalizes, if the price continues to move in the trade direction and reaches within x proximity of an active counter direction zone, the price is now moving close to a risky zone. Any active opposite direction zone will often also be a potential entry opportunity for an opposite direction trade (depending on entry price pattern confirmation, WVMI, and other signals). Therefore, this moment also warrants active monitoring for additional signals to make quick exit decisions. Some of these risky zones may also be the same candidate reference zones we used during entry to set our initial take profit. Some risky zones may be closer to the initial take profit, and others further. Thus there isn’t just a single risky zone, and as price moves we may approach different ones at each level depending on the prior zones established. Risky zones can be both active & inactive. When MS reverses, although the prior structures’ zones all become inactive, as the reversed structure travels further, it will likely pass by different key levels and past inactive zones from the previous structure. Each of these zones can be considered risky zones where the price may get to and rebound / reverse once again. 


## 9. Portfolio Risk

In the long run, when we mimic real trading, we will add in more complex factors such as margin, spreads, loan/borrowing rate, balances, position sizing, portfolio management, etc. We won’t go into too much details on those yet. However, one concept I do want to capture to help with calculating returns and risk is “risk per trade” or “portfolio to risk on each trade”. This will work in conjunction with our entry, stop loss and take profits settings. The idea is that we set a % of portfolio we are willing to risk on each trade. This could be anywhere from 2% - 5% (we can test different levels). So when coupled with risk-reward ratio, this will help anchor the approximate initial portfolio % loss vs. % gain given our stop loss & take price targets relative to entry price and total portfolio value. For simplicity, in the beginning we will just assume our portfolio value is 1. So if we risk 2%, a losing trade will result in 0.98 portfolio (-2%) return) while a winning 3x trade would result in 1.06 (+6% return). 


## 10. Additional More Complex Components / Strategies (Parking Lot)

1. Alternate POI zones / POI re-search when initial POI zone is broken
2. For now there are no rules that prevent multiple entries on the same zone. A basic example would be a set & forget order triggering, then another entry set based on entry price pattern confirmation. We may need to set restrictions & additional rules here to limit total entires from the same zones & conditions for 2nd / 3rd entry, etc. 
3. Risk management based on confidence: risk higher % of portfolio when signals indicate higher confidence for certain trades vs. others. This may also work in tandem with #2 above where say we risk higher % on the earlier trades on the same zone, or vice versa (would need to be tested & optimized). 
4. Split a single trade into multiple. This would apply to a trade where we’ve set the entry price, but have various different options for what we can set as stop loss & take profit. In such cases, we can choose to split this trade into different pieces with the same entry price but different risk/reward ratio. E.g. a 3% risk trade can be split into 2% risk at 3x take profit & another 1% at 5x take profit. In this scenario, we would need to consider whether to maintain a single active trade MS (which would break our previous 1:1 between trade & MS rule) OR maintain 2 MS that would be identical since the trade entry price are the same, meaning triggering 1 order would also trigger the other, which make these 2 trades effectively a single trade. 
5. When making quick exit decisions, we can choose to exit partially rather than the entire position. Would need to optimize 

More will probably be added later on.

---

# Appendices — the engineering side of the thesis (Claude's; edited in place as items resolve)

## A. Where the thesis meets the engine today

| Thesis term | Engine today | Status |
|---|---|---|
| BOS / CTS zone, inner / outer | `KLZone` (`zones/kl_zones_v1.py`), `meta["inner"]` / `meta["outer"]`; a BOS zone's outer = the BOS level (`source_price`) | exists |
| POI zone | `POIZone` (`zones/poi_zones.py`): the IC candle's high–low; inner = top (buy) / bottom (sell) | exists |
| "Active" zone | KL: `meta["status"]` + `activation_history`; POI: per-candle active / inactive / ended (the two-stroke imbalance fill turns it inactive; POI_ZONES_SPEC "Zone Data Fields") | exists — whether the thesis's "active" means this: OQ-4 |
| Base / IC strength | POI: `ip_rank` + the ranking fields (POI_ZONES_SPEC §3, the IC identification steps); KL: `meta["base_pattern"]` | labels exist, no score |
| Zone strength score | `KLZone.strength` = 0.0 always; `POIZone` has no strength field | to build |
| sd / opp_sd proximity trigger | `ZoneProximityTrigger` (`zones/zone_proximity.py`): per cycle, alternating, within 8 / 5 / 3 pips (H1 / M15 / M5) of the reference zone's inner | exists |
| WVMI breakout / pullback momentum | `WVMIRecord.breakout_momentum` / `pullback_momentum` (one record per cycle's BOS zone); every temporary LP with the candle it became the LP (`lp_rows[].as_of_idx`) — so the value as of any candle is knowable | exists |
| Probe | `structure/unified_probe.py` (Phase 1 deterministic; Phase 2 MS-based, `stop_after_cts_established`) | exists for main / subs; the active-trade probe's reset + finalize rules are new |
| "CTS-established / BOS confirmed moment" | ONE moment in the engine: `BOS_CONFIRMED` is emitted together with the cycle's `CTS_ESTABLISHED`; `ev.idx` = the moment, `meta["bos_anchor_idx"]` = the anchor (GLOSSARY) | exists — the thesis wording matches |
| Parent / sub, lenses, pool | `H1.main`; the M15 subs (`multitf/`, the sub-structure pool — PART4 §17); the confluence / counter lenses | exists |
| `TradeIntent` | `common/types.py` (id, timeframe, formed_at, direction, entry, stop, tps, rr, meta) — the frozen interface (PROJECT_PRINCIPLES §2), never used | interface only |
| A stable zone ID | none: a zone is identified by (structure path, sub, structure_id, cycle_id, kind) spread over fields | to build — entry windows, orders, TP / risky-zone references all key on it |
| Entry proximity trigger, entry window, orders / trades / fills, the active-trade MS, risky zones, the flipped prev-BOS zone, entry / exit candle patterns, 5M data, bid / ask prices | — | to build |

## B. Open questions

**[Before the baseline]** = needed before the first set-and-forget BOS / POI bounce build. **[Focused session]** = its own
session later. Closed items are struck through with the answer and date, and the thesis text above is edited to match.

> **RE-OPENED 2026-12-19 — OQ-1…OQ-4's answers are PROVISIONAL.** The user, revisiting them (2026-12-11 → 19): some
> answers were given "without giving them too much thought"; and every worked example so far let an order on an H1
> zone take an M15 sub zone as its TP — invalid under the user's TP rule (a TP reference zone is of the same or a
> higher TF than the order's zone, §6.2), so "this is not an example that I can evaluate your baseline question off
> of". The stop-loss / take-profit spec (OQ-19) comes first, and the user asked to SEE each example play out candle by
> candle rather than read candle indices ("show, don't tell" — `BUILD_REMINDERS.md` addendum 2026-12-19): the baseline
> questions resume in the replay viewer. The answers and their thesis edits stay in place, marked provisional, until
> each is re-asked; OQ-5 (asked 2026-12-06, session ended before the answer) and OQ-6 wait as well.

- ~~**OQ-1 When a set-and-forget order is created vs when it can fill**~~ **CLOSED 2026-12-06 — draft at the zone's
  activation, lock at its entry window's opening** (the user's pick, "Draft early, lock at window"; the answer and its
  consequences at the end of this entry; §2 item 2 and §8.2 edited to match). [Before the baseline]. §3: the entry-type
  decision is taken "when proximity is triggered" — the cycle's first sd proximity trigger (an H1, per-cycle,
  alternating trigger). §8.2: the order's parameters are set "far in advance", and it fills only while the zone's
  entry window is open (the per-zone entry proximity trigger). Which moment creates the order and computes its entry /
  stop / TP / RR — the zone's activation, the parent cycle's first sd trigger, or the window's opening? It matters: the
  TP candidates and the RR check use what is known at that moment, and a sub zone that forms later in the pullback does
  not exist yet at an earlier moment (in the example, the pullback's sub 3 cycle 2 POI is confirmed at 12-31 10:45 —
  after the first sd trigger, 748 = 12-31 02:00, before the window opens, 761 = 12-31 15:00). **Worked example
  (2026-11-09, CORRECTED 2026-12-06 — S_X1, H1 structure 0 cycle 1, buy):**
  `engine_v2/plans/thesis_oq_inputs/oq1_order_moment_example.py` / `.txt` (+ `fetch_m15_frame.py` →
  `m15_candles_S_X1.csv`) — the fill moment is the same under every option (the window gates it); what changes is the
  TP candidate set. The POI order (3.6-pip zone → 5.6-pip stop) fills at 751 and stops at 753 under every option that
  trades. The BOS-zone order fills at 761: created at the zone's activation (652) no opposite zone is known above the
  entry → no RR ≥ 3 target → SKIP; created at the first sd trigger (748) the nearest is sub 3 cycle 2's BOS zone (67
  pips, RR 4.3), never reached → stopped at 897 (−1R); created at the window opening (761) sub 3 cycle 2's POI is known
  (59 pips, RR 3.8) → touched at 825 (+3.8R) — by under a pip (peak 0.58105 at 826 vs TP 0.58096), so with the spread
  the exit (bid) side may not have reached it (OQ-6 / OQ-7 / BP-4). One example, not evidence. **The correction:**
  the 2026-11-09 version placed an M15 zone by its CSV `start_time` (its base / IC candle — historical), not its
  `confirmed_idx` (when it became known), a look-ahead: it showed activation −1R (a sub 2 CTS target not yet known) and
  the first sd trigger +3.8R (the sub 3 POI not yet known). The user decided on that version; the corrected one points
  the same way, more strongly (only the window opening wins). GOTCHAS "A Zone's `start_time` Is Its Base / IC Candle".
  **Answer (the user, 2026-12-06):** a set-and-forget order is DRAFTED at the zone's activation — visible on the
  charts / logs, updated as zones appear and end (TP candidates, the RR check), each update using only what is known at
  that candle — and LOCKED when the zone's entry window opens, which is also when it is placed (live: sent to OANDA as a
  limit order; a resting broker order fills on any touch, so "fills only while the window is open" = placed at the
  opening, cancelled at a permanent close; a temporary close = cancel + re-place, OQ-5). The trades = "lock at the
  window opening"; the draft is display-only. The other moments — lock at the zone's activation, at the parent cycle's
  first sd trigger, the per-zone mix (parent zones at the first sd trigger, sub zones at their activation) — stay
  switchable variants to backtest against it (reminder 6; H-16). §3's entry-type decision moment ("when proximity is
  triggered") is not changed by this answer — it is settled with zone strength (Part 2d).
- ~~**OQ-2 Which zones take entries**~~ **CLOSED 2026-12-06 — every active BOS / POI zone, parent and sub, WITH and
  AGAINST the parent trend, each trade tagged** (the user's pick, "Both, tagged"; §8 edited to match). [Before the
  baseline]. §8: "every active POI & BOS zones on both parent & sub TF".
  Including the counter-lens subs' zones — structures against the H1 direction, i.e. counter-trend trades — or the
  confluence ones only (§1: "BOS & POI are both confluence with MS zones")? CTS zones are not entry zones (they are TP /
  risky-zone references) — confirm. **The label (found building the example):** a sub's LENS is not its trend
  relation — sub 1 sits in the confluence lens CSV (born by sub 0's reversal there) but is a sell structure while H1
  is a buy (its `relative_dir_segments` = counter). WITH / AGAINST = the zone's side vs the H1 structure direction at
  the moment the order locks. **Worked example (2026-12-06, S_X1):**
  `engine_v2/plans/thesis_oq_inputs/oq2_entry_zones_example.py` / `.txt` — all 39 BOS / POI zones (H1 + every M15 sub,
  de-duplicated across lenses) through the OQ-1 rule (lock at the window opening), the rest illustrative (entry /
  stop 1 pip outside the inner / outer; window = within 8 p (H1 zone) / 5 p (M15 zone) of the inner, closed only when
  the zone ends; TP = the nearest opposite zone known at the lock with RR ≥ 3, else skip; one order per zone; M15 mid
  candles, a candle touching both stop and TP = the stop). AGAINST (M15 subs): 7 windows, 7 filled, 4 TP / 3 stop,
  +17.1R; WITH H1 zones: 5 windows, 1 skip, 4 filled, 1 TP / 2 stop / 1 open, +2.0R; WITH M15 sub zones: 10 windows,
  1 skip, 8 filled, 1 TP / 7 stop, −0.6R; 17 zones never got a window. 19 trades in a window holding an H1 reversal
  (which flatters pullback trades) — not evidence. The against-trend trade's TP is often the parent zone where the
  with-trend order waits (sub 3 cycle 2 POI sell → TP the H1 buy POI, +8.9R). **Answer (the user, 2026-12-06):** both
  — every active BOS / POI zone on the parent and the sub TF takes entries, including the sub structures against the
  parent trend; every trade carries a WITH / AGAINST tag (the zone's side vs the parent structure direction at the
  lock moment), so the WITH-only view is a filter of the same run (H-17). CTS zones are not entry zones (§1's
  strategies are BOS / POI / prev-BOS bounces). Consequence: opposite positions can be open together (S_X1: sub 6's
  buy and sub 7's sell + the H1 sells, Jan 16–19) — OQ-15.
- ~~**OQ-3 The entry proximity trigger's candles and distances**~~ **CLOSED 2026-12-06 — M15 candles' wick within
  the zone TF's own proximity distance (8 p an H1 zone, 5 p an M15 zone)** (the user's pick, "M15 wick, zone TF's
  distance"; §8.1 edited to match). [Before the baseline]. §8.1: "when the subordinate
  structure moves within proximity" — tested on the sub TF's candles (M15) or the lowest TF's (5M)? One distance per
  zone TF (an H1 zone vs an M15 zone)? "Must be <= thresholds used for sd & opp_sd zones proximity triggers (to avoid
  conflicts)": which conflict, and ≤ which TF's value (8 / 5 / 3 pips)? Wick (high / low) or close? **The conflict
  (Claude's reading, given with the question):** the sd proximity trigger is §3's entry-type decision point (on H1 it
  also starts the subs) — a zone's entry window should not open before it; the engine's sd / opp_sd triggers test a
  candle's WICK within the structure TF's distance (`zone_proximity.py`; H1 8 / M15 5 / M5 3 pips), so "≤" caps an
  H1 zone at 8 and an M15 zone at 5. **Worked example (2026-12-06, S_X1):**
  `engine_v2/plans/thesis_oq_inputs/oq3_entry_trigger_variants.py` / `.txt` (the OQ-2 census with the trigger
  varied; `oq2_entry_zones_example.py` takes `<h1 pips> <m15 pips> <wick|close>`): 8/5, 5/5 and 3/3 pips on the
  wick → identical trades (19 filled, +18.5R; only lock moments / a few TP targets move); 1/1 wick → a +6.4R trade
  lost (M15 sub 0 cycle 1 POI: the 12-02 10:45 candle both opens the window and dips to the entry — the order exists
  only after that close, price never returns); 3/3 on the CLOSE → the +8.9R sub 3 cycle 2 POI trade lost (a wick-only
  touch). **Answer (the user, 2026-12-06):** M15 candles, wick, the zone TF's own distance — the maximum the "≤"
  allows, the order placed earliest, the engine's existing parameters (`DEFAULT_PROXIMITY_PIPS`) and wick test. The
  other tests (one smaller distance, a close test, 5M candles once Part 2a builds them, a distance scaled to the
  zone's height) are variants (H-18).
- ~~**OQ-4 "Active", "broken" and "fresh" — three definitions**~~ **CLOSED 2026-12-06 — active = the engine's
  lifecycle; broken = an M15 close strictly beyond the outer; fresh = unbroken (hard) + untouched (graded, Part 2d)**
  (the user's picks, "M15 close beyond outer" + "Agree as proposed"; §3 and §8.2 edited to match; the answer at the end
  of this entry). [Before the baseline]. (a) Does "active zone" mean the
  engine's per-candle lifecycle (KL status; POI active / inactive after an imbalance fill / ended)? (b) "Broken": a
  close beyond the outer (like the engine's "passed proximity zone" rule: a close strictly beyond the outer edge) or a
  wick, and on which TF's candles? For a BOS zone a break of its outer is a break of the BOS level, i.e. that
  structure's reversal. (c) §3 "Freshness" holds two things: not retraced close to before (a graded strength factor)
  and not broken (a hard entry requirement) — proposed as two separate definitions. **Worked example (2026-12-06,
  S_X1):** `engine_v2/plans/thesis_oq_inputs/oq4_zone_break_example.py` / `.txt` — for the 39 BOS / POI zones under
  OQ-1–3's rules, when price first went beyond the outer while the zone was usable: of the 22 zones with a window,
  NONE broke before its window opened under any test (M15 close / M15 wick / H1 close), so the definition changes no
  baseline trade (one order per zone, on its first approach). M15 close: 4 between fill and stop (15–30 min before the
  stop), 5 by the stop candle, 3 after the exit, 9 never, 1 after an unfilled window; M15 wick: 10 between fill and
  stop, 1 ON the window candle (M15 sub 0 cycle 4 POI, skipped anyway — no RR ≥ 3 target); H1 close (the 5 H1
  zones): 3 after the exit, 2 never. It matters later: the window's permanent close / an unfilled order's cancel
  (OQ-5), re-entries on one zone (§10 item 2), quick exits (§8.6). **Answer (the user, 2026-12-06):** (a) active =
  the engine's per-candle lifecycle (KL: confirmed → next cycle / reversal / same-direction replacement; POI: the same,
  inactive while its imbalance is filled); (b) broken = an M15 candle CLOSES strictly beyond the zone's outer edge (the
  operating TF; the engine's "passed proximity zone" form; wicks do not break) — a broken zone takes no new order,
  its unfilled order is cancelled, its window closes for good; (c) freshness = two definitions: UNBROKEN (hard, = b)
  and UNTOUCHED since it formed (a graded zone-strength factor, Part 2d). Variants (H-19): a wick break, the zone's
  own-TF close, a close ≥ x pips beyond, no price break (lifecycle only).
- **OQ-5 When an entry window closes** [Before the baseline — a minimum]. §8.2 leaves it TBD; the baseline needs at
  least one rule. Proposed minimum: permanently closed when the zone breaks (OQ-4b) or its lifecycle ends; the "within
  xx% of the sub proximity trigger gap" idea and re-opening later. Without a time / distance close, a set-and-forget
  order stays fillable on any later revisit of the zone — intended?
- **OQ-6 RR notation** [Before the baseline]. The text says "≥ 1:x" / "1:3" (risk : reward), "3:1 risk-reward ratio"
  and "3x RR" for the same rule. Proposed single wording: **RR = reward ÷ risk ≥ 3**, risk = |entry − stop|, reward =
  |TP − entry|; **R** = the trade's initial risk (+2R = twice the risk won). And: is RR checked on prices that include
  the spread (a buy fills at the ask; its stop triggers on the bid)? Proposed yes (BP-4).
- **OQ-7 The "slightly outside" buffers and the TP edge** [Focused session; the baseline uses defaults]. "Slightly
  outside the inner / outer": a pip value, a fraction of the zone, an ATR fraction? TP "around areas of … zones of the
  opposite direction": at the opposite zone's inner, a buffer before it, or inside it? How far back do "past" zones go
  (inactive zones of ended structures; which TFs)?
- **OQ-8 "Mopping"** [Focused session]. Not a standard candle-pattern name — please define it. (A guess to confirm or
  reject: a wick that sweeps a recent low / high and closes back inside — a "liquidity sweep" / "stop hunt".)
- **OQ-9 Pinbars and the candle-direction confirmation** [Focused session]. The engine classifies pinbars with a
  direction (the classic single-candle rejection), and register §D.3 holds "the candle-direction / rejection
  confirmation at a zone touch"; neither is in §5's list. Is a pinbar an entry confirmation pattern (or deliberately
  not)? Does §5's "the pattern's direction must match the zone's" absorb the §D.3 item?
- **OQ-10 The double-bounce timeframes** [Focused session]. §1: "likely 1H + 5M"; §8: the 5M TF runs no MS until a
  trade fills, so there are no 5M POIs before an entry. A lower-TF POI bounce after an H1 zone bounce is what the
  H1 → M15 confluence subs already produce (a confluence sub starts at the H1 sd trigger; its POIs are the lower-TF
  POIs). 1H + 15M fits the engine as built; 1H + 5M needs a 5M MS before entry. Which is meant?
- **OQ-11 The prev-BOS bounce window** [Focused session]. "Immediately post reversal only, within active cycle": the
  reversed structure's cycle 0 only? Until its first BOS_CONFIRMED? Which TF(s)? The engine ends the prior structure's
  zones at the reversal (`end_reason` reversal), so the flipped zone is a new zone object (side and inner / outer
  swapped). Industry name: a polarity flip / "breaker" (broken support acting as resistance).
- **OQ-12 Risk per trade — a % of what** [Before sizing is used]. §9's 2%: of the current portfolio value (compounding:
  the next trade risks 2% of 0.98) or of the starting value? A cap on the total open risk across concurrent trades
  (several same-direction trades on overlapping zones of one pair are close to one bet)? Note: 2–5% per trade is high
  against common practice (0.5–2%): 10 losses in a row cost −18% at 2% (0.98^10 ≈ 0.82) and −40% at 5% (0.95^10 ≈
  0.60); at a 30% win rate a given run of 10 trades is all losses with probability 0.7^10 ≈ 2.8%, so over a few
  hundred trades such a run is likely.
- **OQ-13 The partial take-profit vs the RR rule** [Focused session]. §8.5 strategy 1 exits ⅓ at the TP and lets ⅔ run
  on the stop: a trade that hits TP1 (3R) and later stops at breakeven makes ⅓ × 3R = +1R, not +3R. Fine as a design,
  but strategies must be judged on realised R (expectancy) — the RR ≥ 3 check at entry is the reward potential, not
  the payoff. With finalize condition 2 (⅔ of the way to TP → stop to breakeven) that sequence will be common.
- **OQ-14 The await-confirmation entry price** [Focused session]. §2: "close to / around the close & open of the last
  candle" — one reference is needed (the close, the open, mid-body, a retrace fraction). May the order be marketable
  (a buy limit at / above the current price fills at once — the "mimics a market order" case) or must it rest?
- **OQ-15 Overlapping windows and orders** [Focused session; the baseline: allow + log]. Several zones can sit in one
  price area (a sub BOS zone inside an H1 POI; one sub on two lenses), each with its own window — one move could open
  several same-direction trades. Parking-lot item 2 covers repeat entries on ONE zone; overlap across zones /
  structures is a separate case. Since OQ-2 (both trend relations take entries), OPPOSITE-direction positions can be
  open together too (S_X1: sub 6 cycle 0's buy vs sub 7 cycle 0's sell + the H1 structure 1 sells, Jan 16–19): the
  in-house model tracks them as separate trades; an OANDA account that does not allow hedging (US accounts: FIFO,
  positions net per pair) cannot — the live translation decides (reminder 9).
- **OQ-16 The 5M TF vs the planned M5 lens** [Before Part 3]. Register §D.3 "The M5 layer" was a pooled sub lens
  `H1.main >> M5.counter` (the Part 4 vision's 4th chart). §8's 5M is an entry / active-trade TF with one MS per trade
  and no pooled structures. Is the M5 lens superseded by it?
- **OQ-17 Active-trade probe details** [Part 3's focused session]. (a) "New lowest low" and "⅔ of the way to our take
  profit": wick or close, mid or bid / ask? (b) With a TP ladder (§8.5 strategy 2), "take profit" = TP1. (c) Stops
  only ever tighten (never move against the trade) — confirm as a rule. (d) The MS has back-filled look-ahead windows
  (MARKET_STRUCTURE_SPEC "Look-ahead windows without rewinds"), and the range label is applied from its start candle
  though confirmable up to 5 candles later (register §F): a stop decision must read events by their MOMENT only, and
  the range label's look-ahead must be fixed — or never read — before the active-trade MS drives stops.
- **OQ-18 Document structure** [Housekeeping]. §7 lists the three in-trade decisions; their detail sits in §8.4–§8.6
  under the multi-TF heading. Proposed (on your OK): move §8.4–§8.6 under §7, and fix the typos (§8.5 "existing ⅓" →
  "exiting ⅓", "around around"; §9 "take price targets"; §10 "entires"; §8.3.1 "The lifecycle start_idx of is").
- **OQ-19 The stop-loss / take-profit spec** [Before the baseline — added by the user 2026-12-19]. The user: "I have
  not specified the exact details of the stop loss & take profit logic yet. That needs to be finalized in of itself.
  Those specs will include aspects such as for orders that are made on specific zones, the TP of that order should be
  using a reference zone that is of the same or higher TF." The TF rule is recorded in §6.2; the rest of the spec
  (which reference zones, past vs active, the edge of the zone used, the stop's buffer and the zone-size adjustment,
  how stop and TP trade off against the RR ≥ 3 rule) is the user's to give — OQ-7 and OQ-13 fold into it.

## C. Hypotheses to test (each thesis claim, with its measurement)

Standard measurement unless stated: the realised R per trade (or per candidate entry) of a variant → expectancy (mean
R), win rate, average win / loss in R, profit factor, maximum drawdown in R, trade count; compared with a named
baseline variant; judged on windows not used to design the rule (BP-8).

| # | Claim (§) | Test |
|---|---|---|
| H-1 | Price retracing to an active BOS / POI zone rebounds (§1) | Zone-touch outcomes (+3R before the stop?) vs the same rule at random levels of the same distance |
| H-2 | Strong zones rebound more than weak ones (§3: base pattern / IC rank, imbalance strength, freshness, wave momentum / angle) | Outcome by each strength factor alone, then combined |
| H-3 | BOS zones: breakout momentum > 1 (> 1.2) with pullback ≤ 1 (≤ 0.8) raises the win rate (§4) | BOS-bounce outcomes split by the WVMI pattern as of the touch |
| H-4 | POI zones: the reverse WVMI pattern raises the win rate (§4) | POI-bounce outcomes split the same way |
| H-5 | WVMI adds little in forex (§4, the user's own expectation; OANDA volume is tick volume) | H-3 / H-4 effect sizes vs zero |
| H-6 | Await-confirmation entries win more often than set-and-forget, at the cost of missed trades (§3) | Both entry types on the same zone touches: win rate, expectancy, trades missed |
| H-7 | RR ≥ 3 keeps the strategy profitable at a lower accuracy (§6.2) | Expectancy as x varies (2 / 2.5 / 3 / 4); the entries the filter skips |
| H-8 | Structure-based stop updates (the active-trade MS) beat a fixed stop / TP (§8.4) | The same entries, management on vs off |
| H-9 | Finalize at ⅔ of the way to TP (§8.3.1) | Expectancy across values |
| H-10 | TP strategies 1 / 2 / 3 (§8.5) | The same entries under each |
| H-11 | Quick exits protect more profit than they cut from winners (§8.6) | Each exit signal on vs off; the MFE given up vs the loss avoided |
| H-12 | Double bounces: higher accuracy and RR, fewer trades (§1) | Vs the single bounces |
| H-13 | Parent-TF zones are better TP references than sub zones (§6.2, "tbd") | TP hit rate and expectancy by TP source |
| H-14 | The retracement shape / angle into a POI predicts the rebound (§5) | Outcome by the measured shape |
| H-15 | Risk per trade 2–5% (§9) | Not a signal claim: growth and drawdown of the R series at each % (BP-5) |
| H-16 | Locking a set-and-forget order at its entry window's opening beats locking it earlier (§8.2; OQ-1's answer) | The baseline (lock at the window opening) vs lock at the zone's activation / at the parent cycle's first sd trigger / the per-zone mix — same fills, different TP / RR-skip sets: expectancy, trades skipped by the RR check |
| H-17 | Trades against the parent trend (sub structures opposite to H1) earn their place (§8; OQ-2's answer) | The baseline's WITH / AGAINST tag: expectancy, win rate and drawdown of each group, and of WITH-only vs both |
| H-18 | The entry proximity trigger's test barely matters within the "≤" cap, but a too-tight one loses fills (§8.1; OQ-3's answer) | The baseline (M15 wick, 8 / 5 p) vs one smaller distance / a close test / 5M candles (after Part 2a) / a distance scaled to the zone's height: fills missed, lock moments, expectancy |
| H-19 | Breaking on an M15 close is the right "broken" test (§3 / §8.2; OQ-4's answer) | Matters once windows close / re-entries / quick exits exist: the M15-close break vs a wick break / the zone's own-TF close / a close ≥ x pips beyond / lifecycle only — orders cancelled, re-entries taken, losses avoided vs winners cut |

## D. Proposed practices (to confirm — reminder 1: proposed with the reason, adopted only once agreed)

- **BP-1 Two layers.** The structure layer (MS, zones, triggers — expensive, deterministic per data window) runs once
  and is saved; the trade layer (windows, orders, fills, management) reads it and never changes it. A trade-rule
  variant re-runs only the trade layer — the efficiency Week 10's optimisation needs (reminder 7). A parameter that
  changes the structure (e.g. a proximity distance) needs a full replay per value and is marked as such.
- **BP-2 As-of reads + a causality test.** The trade layer reads the structure only through an "as of candle t" view (a
  zone that exists, is active and has these bounds at t; a WVMI value with its LP as of t). The safeguard: the
  decisions a full-window run takes at t must equal those of a run on the data cut at t (the engine already gives
  bounded MS runs truncation semantics — LANDMINES "Bounded MS Runs Must Not Read Past `end_idx`"). Look-ahead is the
  classic way a backtest flatters a strategy.
- **BP-3 An event-sourced order / trade lifecycle.** An explicit state machine — intent → pending order → (blocked
  while its window is closed) → filled → partly closed → closed; or cancelled / expired / skipped — every transition an
  event with its reason, like the structure events. Skipped decisions are logged with their reason too (e.g. "RR 2.4 <
  3"): the no-trade log tests the thesis as much as the trades do.
- **BP-4 A fill model with the spread.** The data are OANDA mid candles today (`data/provider_oanda.py`, `price="M"`,
  no caller overrides it); OANDA also serves bid and ask candles. A buy limit fills when the ask reaches it and a buy's
  stop triggers on the bid (mirrored for sells); a gap through a limit fills at the open; when one candle touches both
  the stop and the TP (or the entry and the stop) the order inside the candle is unknown — resolved on the lower TF
  when possible, else the worse outcome is assumed; a slippage parameter on stops. With M15 POIs of median 3.5 pips
  and a NZD/USD spread typically around 1–2 pips, the spread is a large part of a stop.
- **BP-5 Measure in R; record MAE / MFE.** Results in R need no position size (reminder 9); sizing becomes a layer over
  the R series. Each trade records its maximum adverse and favourable excursion (how far price went against / for it
  before it closed) — the direct measurement behind §2's "the price could continue to drop significantly after entry",
  and the input for the stop-buffer and zone-size questions.
- **BP-6 A candidate table.** Log every entry candidate (zone touch + window) with all its features (strength factors,
  WVMI, pattern, RR) and simulate each candidate's outcome once; a filter variant is then a query over the table, not
  a re-simulation. Valid while trades do not interact — a rule that does (a cap on open trades, one entry per zone)
  needs the full simulation.
- **BP-7 Strategy versions.** Every trade-layer run is stamped with its strategy config's name + hash (PROJECT_PRINCIPLES
  §8).
- **BP-8 Design windows vs test windows.** Decide early which windows the rules are designed and tuned on and which are
  held back; walk-forward in Week 10 (PROJECT_PRINCIPLES §6). The reference window has 10 H1 KL zones and 2 H1 POIs —
  a handful of trades; the claims need years of data and several pairs.
- **BP-9 OANDA-shaped objects.** OANDA v20 has orders (a LIMIT order can carry its stop-loss / take-profit "on fill"),
  trades and positions. Two thesis behaviours have no broker equivalent: an order "blocked" while its window is closed
  (→ the engine holds the order and submits it only while the window is open, or cancels and re-places it), and
  partial take-profits (→ tranches, BP-10).
- **BP-10 Tranches.** One fill = one trade = one active-trade MS (the 1:1 rule), split into tranches with their own
  exits (TP1 ⅓, TP2 ⅓, a runner) — the shape §8.5's partial exits and parking-lot item 4 both need, without a second MS.

## E. Changelog

- 2026-11-09 — v1: the user's paste (`inputs/thesis_20261109_original.md`), headings numbered §1–§10, the body text
  unedited; appendices A–E added by Claude.
- 2026-12-06 — OQ-1 closed (the user: "Draft early, lock at window"): §2 item 2 ("can be set as limit orders far in
  advance and when price is still far from the order price") and §8.2 ("we set the parameters of the trade … far in
  advance") edited — a set-and-forget order is drafted from the zone's activation, locked and placed when its entry
  window opens; H-16 added (the other lock moments as variants). OQ-1's question text: the "a sub zone does not exist
  yet at the parent's first sd trigger" wording corrected. The worked example CORRECTED (an M15 zone placed by its
  `confirmed_idx`, not its `start_time` — a look-ahead in the 2026-11-09 version): activation → SKIP, first sd
  trigger → −1R, window opening → +3.8R (was −1R / +3.8R / +3.8R); the decision stands.
- 2026-12-06 — OQ-2 closed (the user: "Both, tagged"): §8 edited — every active BOS / POI zone on the parent and
  sub TF takes entries, including the sub structures against the parent trend, each trade tagged WITH / AGAINST;
  CTS zones are not entry zones. H-17 added; OQ-15 gains the opposite-direction positions (hedging vs a FIFO
  account). Worked example `plans/thesis_oq_inputs/oq2_entry_zones_example.py` / `.txt`.
- 2026-12-06 — OQ-3 closed (the user: "M15 wick, zone TF's distance"): §8.1 edited — entry proximity = an M15
  candle's wick within the zone TF's own proximity distance of its inner (8 p an H1 zone, 5 p an M15 zone); H-18
  added. Worked example `plans/thesis_oq_inputs/oq3_entry_trigger_variants.py` / `.txt`.
- 2026-12-06 — OQ-4 closed (the user: "M15 close beyond outer" + "Agree as proposed"): §3 freshness split into
  unbroken (hard; broken = an M15 close strictly beyond the outer) + untouched (graded, Part 2d); §8.2 gains the
  broken test and the meaning of "active" (the engine's per-candle zone lifecycle); H-19 added. Worked example
  `plans/thesis_oq_inputs/oq4_zone_break_example.py` / `.txt`.
- 2026-12-19 — the user's TP rule added to §6.2 (a TP reference zone is of the same or a higher TF than the
  order's zone); OQ-19 "The stop-loss / take-profit spec" added [Before the baseline]; OQ-1…OQ-4 RE-OPENED as
  provisional (their examples used lower-TF TPs for H1 zone orders; the user wants each example shown in a replay
  viewer — `BUILD_REMINDERS.md` addendum 2026-12-19).
