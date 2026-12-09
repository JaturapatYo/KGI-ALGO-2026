# NOBITA076 รุ่น R42a: กลยุทธ์จัดพอร์ตเชิงปริมาณแบบออฟไลน์สำหรับหุ้น SET50 (KGI ALGO 2026)

# แนวคิด: ถือหุ้นให้ขึ้นลงตาม SET50 แล้วเอียงไปทางหุ้น beta สูงกับหุ้นที่โมเมนตัมดี
# - ทุกวันคำนวณน้ำหนักใหม่จากราคาปิดถึงเมื่อวาน: 60% เป็นตะกร้าเลียนแบบ SET50 (NNLS ที่เลี่ยงหุ้นช่องราคาแพง)
#   อีก 40% แบ่งเท่าๆ กันให้หุ้น beta สูงสุด 15 ตัว แล้วปรับตามคะแนนโมเมนตัม ถือไม่เกิน 20% ต่อตัว
# - วันที่ 2 เป็นต้นไปขยับเข้าหาเป้าแค่ครึ่งทาง และขยับเฉพาะตัวที่ห่างเป้าเกิน 0.25% ของพอร์ต เพื่อคุมต้นทุนซื้อขาย
# - ลงทุน 90% ตอนตลาดนิ่ง แล้วเพิ่มจนถึง 99% เมื่อ SET50 ร่วงจากราคาปิดวันแรกถึง 3%
#   (เพดาน Max DD ของการจำลอง = 1.5 เท่าของ DD ของ SET50 ตลาดนิ่งเพดานจะแคบ จึงถือเงินสดกันไว้)
# - วันแรกทยอยซื้อ 4 ช่วง: 10:15 ซื้อ 10% ของเป้า, 11:30 ครบ 50%, 14:45 ครบ 75%, 15:45 ครบ 100%
# - ไม่มีกฎขายเฉพาะตัวที่กำไร ตัวที่ต้องลดสัดส่วนถูกขายตามแผนเหมือนกันทุกตัว

# การส่งคำสั่ง: ในระบบจำลองทุกคำสั่งเป็น IOC และได้ราคาล่าสุด +1 ช่อง (ซื้อ) หรือ -1 ช่อง (ขาย) เสมอ
# - ส่ง limit ข้ามราคาล่าสุดไป 1 ช่อง และส่งเฉพาะตอนไม้ล่าสุดเกิดฝั่ง bid (ตอนซื้อ) หรือฝั่ง offer (ตอนขาย)
#   เพื่อให้ต้นทุนใกล้ราคาเสนอจริงมากที่สุด
# - 16:15-16:29 ส่ง market ให้จบส่วนที่ยังเหลือ
# - ตั้งแต่ 16 พ.ย. 2026 ใช้ตารางช่วงราคาใหม่ของตลาดหลักทรัพย์ฯ
# - ค่าที่ระบุว่า "ปิดอยู่" เป็นพารามิเตอร์จากการทดลองรุ่นก่อนหน้า รุ่นนี้ไม่ได้เปิดใช้งาน
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.optimize import minimize, nnls

from strategy.base import BaseStrategy


class NOBITA076(BaseStrategy):
    # หุ้นที่กลยุทธ์เลือกถือได้ (48 ตัว)
    UNIVERSE = ["ADVANC", "AOT", "AWC", "BANPU", "BBL", "BCP", "BDMS", "BEM", "BH", "BJC", "CCET", "COM7",
                "CPALL", "CPF", "CPN", "CRC", "DELTA", "EGCO", "GPSC", "GULF", "HMPRO", "IVL", "KBANK", "KKP",
                "KTC", "LH", "MINT", "MRDIYT", "MTC", "OR", "OSP", "PTT", "PTTEP", "PTTGC", "RATCH", "SCB",
                "SCC", "SCGP", "TCAP", "TFG", "THAI", "TIDLOR", "TISCO", "TOP", "TRUE", "TTB", "TU", "WHA"]
    COMPETITION_START = "2026-11-02"    # วันแรกของการแข่ง ใช้นับว่าวันนี้เป็นวันที่เท่าไหร่
    CORE = 'nnls'                       # วิธีหาตะกร้าเลียนแบบ SET50 NNLS ที่ลงโทษหุ้นช่องราคาแพง
    HISTORY = 300                       # ขอราคาย้อนหลัง 300 วัน
    FIT_DAYS = 120                      # ใช้ผลตอบแทน 120 วันล่าสุดหาน้ำหนักและ beta
    COST_MU = 300.0                     # ยิ่งมากยิ่งเลี่ยงหุ้นที่ 1 ช่องราคาแพงเมื่อเทียบกับราคา
    THETA, N_HIGH, CAP = 0.4, 15, 0.20  # 40% ของพอร์ตไปที่หุ้น beta สูงสุด 15 ตัว, ถือไม่เกิน 20% ต่อตัว
    REBAL_DAYS = tuple(range(1, 21))    # คำนวณน้ำหนักใหม่ทุกวัน (วันที่ 1-20)
    REFILL_DAILY = True                 # เงินสดเหลือเกินแผนเกิน 2% ของพอร์ต ซื้อเติมได้ทุกวัน
    BETA_T = 1.07                       # ปิดอยู่ (ใช้กับ CORE "beta" ของรอบ 21)
    TRANCHE = 0.1                       # วันแรกช่วง 10:15 ซื้อ 10% ของเป้า (ดู DAY1_STEPS)
    DAY1_SPREAD = True                 # วันแรกทยอยซื้อตาม DAY1_STEPS แทนการซื้อทีเดียว
    DAY1_STEPS = (("10:15", None), ("11:30", 0.50), ("14:45", 0.75), ("15:45", 1.0))   # ถึงเวลานี้ซื้อสะสมได้กี่ส่วนของเป้า (None = TRANCHE)
    LAM = 0.3                           # แรงเอียงตามโมเมนตัม: น้ำหนัก x exp(0.3 x คะแนน z)
    TREND_DAYS = 0                      # ปิดอยู่ (รอบ 27: ถือเฉพาะหุ้นที่ขาขึ้น)
    TREND_MODE = 'A'                    # ใช้คู่กับ TREND_DAYS
    TREND_FLOOR = 0.62                  # ใช้คู่กับ TREND_DAYS
    TRADE_RATE = 0.5                    # วันที่ 2 เป็นต้นไป ขยับเข้าหาเป้าวันละครึ่งทาง
    STOP_DD = 0.0                       # ปิดอยู่ (รอบ 32: ตัดหุ้นที่ราคาต่ำกว่าจุดสูงสุด 20 วัน)
    MAX_TICK_COST = 0.0                 # ปิดอยู่ (รอบ 33: เทรดรายวันเฉพาะหุ้นช่องราคาถูก)
    EXPO_MIN, EXPO_DD_FULL = 0.9, 3.0   # ลงทุน 90% แล้วเพิ่มจนถึง EXPOSURE เมื่อ SET50 ร่วงจากราคาปิดวันแรกถึง 3%
                                        # (เพดาน Max DD = 1.5 เท่าของ DD ของ SET50)
    EXEC = 'dip'                        # วิธีส่งคำสั่ง: ข้ามราคา 1 ช่อง เฉพาะตอนไม้ล่าสุดอยู่ฝั่งที่เราจะเอา (ดู _dip_ok)
                                        # ("passive" = รอที่ bid/ask แบบ 0.2.6, "cross" = ข้ามราคาทุก tick)
    TICK_BY_DATE = True                # ใช้ตารางช่วงราคาใหม่ตั้งแต่ NEW_TICK_FROM ตามประกาศตลาดหลักทรัพย์ฯ
    NEW_TICK_FROM = "2026-11-16"
    COST_TICK_DAY = "2026-11-13"        # ตารางช่วงราคาที่ใช้คิดต้นทุนตอนจัดน้ำหนัก (วันก่อนเปลี่ยนตาราง)
    NEW_STEPS = [0.01, 0.02, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00]   # ช่องราคาใหม่: ราคาต่ำกว่า NEW_BANDS[i] ใช้ช่อง NEW_STEPS[i]
    NEW_BANDS = [2, 5, 10, 25, 50, 100, 200, 400]
    EXPOSURE = 0.99                     # ลงทุนสูงสุด 99%
    GUARD_RATIO, GUARD_EXPOSURE, GUARD_MIN_DD = 1.4, 0.85, 2.0   # ตัวคุม DD: พอร์ตร่วงเกิน 2% และเกิน 1.4 เท่าของ SET50 ให้ลดเหลือ 85%
    BAND = 0.0025                       # ขยับเฉพาะหุ้นที่ห่างเป้าเกิน 0.25% ของพอร์ต
    # วันปกติเทรด 14:32-16:29 (วันแรกเริ่ม 10:15 แต่เว้น 12:28-14:32) · ตั้งแต่ 16:15 ใช้ market
    START, LUNCH_FROM, LUNCH_TO, AGGRESS, LATE, STOP = "14:32", "12:28", "14:32", "14:32", "16:15", "16:29"
    REPRICE_MIN = 5                     # คำสั่งที่ค้างอยู่ (แบบ 0.2.6) ตั้งราคาใหม่ได้ทุก 5 นาที · บน 0.2.7 ไม่มีคำสั่งค้าง
    MAX_REQUOTES = 2
    FEE = 0.00157 * 1.07                # ค่าคอม 0.157% + VAT 7%
    STEPS = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00]   # ตารางช่วงราคาเดิมของ SET (ก่อน 16 พ.ย. 2026)
    BANDS = [2, 5, 10, 25, 100, 200, 400]
    BKK = timezone(timedelta(hours=7))  # เวลาไทย

    # ระบบสร้าง object ใหม่ให้ทุกหุ้นทุกวัน เก็บแผนของวันไว้ที่ class จะได้คำนวณครั้งเดียวต่อวัน
    _plans = {}

    def __init__(self, handler):
        super().__init__("NOBITA076", "NOBITA076", handler, timeframe="1min")
        try:
            self.plan = self._daily_plan()
        except (ValueError, RuntimeError, KeyError, IndexError, ZeroDivisionError):
            self.plan = {}
        self.symbol = None
        self.last_ts = None
        self.held_start = None
        self.active = False
        self.prev_px = None
        self.bid = self.ask = None
        self.order_minute = None
        self.order_vol = 0
        self.requotes = 0

    # ------------------------------------------------------------------ วางแผนรายวัน
    @classmethod
    def _tick(cls, price, day=None, down=False):
        """ช่องราคาของ SET ที่ราคานี้ในวัน `day` ('YYYY-MM-DD') · down=True = ช่องที่ต่ำกว่าราคานี้
        ใช้ตอนขายที่ขอบช่วง เช่น 100.00 ขายได้ 99.75"""
        new = cls.TICK_BY_DATE and day is not None and day >= cls.NEW_TICK_FROM
        bands, steps = (cls.NEW_BANDS, cls.NEW_STEPS) if new else (cls.BANDS, cls.STEPS)
        p = price - 1e-9 if down else price
        for band, step in zip(bands, steps):
            if p < band:
                return step
        return steps[-1]

    @staticmethod
    def _capped(w, cap):
        # ตัดน้ำหนักส่วนที่เกิน cap แล้วเกลี่ยให้ตัวอื่นตามสัดส่วน วนจนไม่มีตัวไหนเกิน
        w = np.clip(np.nan_to_num(w), 0, None)
        w = w / w.sum()
        for _ in range(50):
            over = w > cap + 1e-12
            if not over.any():
                break
            extra = (w[over] - cap).sum()
            w[over] = cap
            free = ~over & (w > 0)
            w[free] += extra * w[free] / w[free].sum()
        return w

    def _weights(self, closes, idx, day=None):
        """น้ำหนักเป้าหมายจากราคาปิดถึงก่อนวันที่คำนวณ (แถว = วัน, คอลัมน์ = UNIVERSE)
        `day` = วันของราคาปิดล่าสุด ใช้เลือกตารางช่วงราคา"""
        rets = closes[1:] / closes[:-1] - 1
        win, rb = rets[-self.FIT_DAYS:], (idx[1:] / idx[:-1] - 1)[-self.FIT_DAYS:]
        ok = ~np.isnan(win).any(axis=0) & ~np.isnan(closes[-1])
        if ok.sum() <= self.N_HIGH:
            return np.zeros(len(self.UNIVERSE))
        R = win[:, ok]
        k = R.shape[1]
        cday = min(day, self.COST_TICK_DAY)  # คิดต้นทุนด้วยตารางช่วงราคาเดิมตลอด กันน้ำหนักกระโดดวันเปลี่ยนตาราง 16 พ.ย. (รอบ 59)
        cost = np.array([self._tick(p, cday) / p for p in closes[-1][ok]])   # 1 ช่องราคาคิดเป็นกี่ % ของราคา
        if self.CORE == "beta":             # ปิดอยู่: fit ครั้งเดียวให้ได้ BETA_T เท่าของ SET50 ไม่มีส่วน beta สูงแยก
            target, pen = self.BETA_T * rb, self.COST_MU * cost ** 2
            fit = minimize(lambda w: np.sum((R @ w - target) ** 2) + np.sum(pen * w ** 2), np.full(k, 1 / k),
                           jac=lambda w: 2 * R.T @ (R @ w - target) + 2 * pen * w, method="SLSQP",
                           bounds=[(0, self.CAP)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                           options={"maxiter": 500, "ftol": 1e-12}).x
            w = np.zeros(len(self.UNIVERSE))
            w[ok] = self._capped(np.clip(fit, 0, None), self.CAP)
            return w
        if self.CORE == "nnls":             # ตะกร้าเลียนแบบ SET50 โดยเลี่ยงหุ้นช่องราคาแพง
            core, _ = nnls(np.vstack([R, np.sqrt(self.COST_MU) * np.diag(cost)]), np.concatenate([rb, np.zeros(k)]))
        else:
            core = minimize(lambda w: np.sum((R @ w - rb) ** 2), np.full(k, 1 / k), jac=lambda w: 2 * R.T @ (R @ w - rb),
                            method="SLSQP", bounds=[(0, self.CAP)] * k,
                            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                            options={"maxiter": 500, "ftol": 1e-12}).x
        core = np.clip(core, 0, None)
        core = core / core.sum()
        # beta ของแต่ละหุ้นเทียบ SET50 แล้วให้ N_HIGH ตัวที่ beta สูงสุดตัวละเท่าๆ กัน
        rbc = rb - rb.mean()
        beta = ((R - R.mean(axis=0)) * rbc[:, None]).sum(axis=0) / max((rbc ** 2).sum(), 1e-12)
        high = np.zeros(k)
        high[np.argsort(-beta)[:self.N_HIGH]] = 1 / self.N_HIGH
        w = np.zeros(len(self.UNIVERSE))
        w[ok] = self._capped((1 - self.THETA) * core + self.THETA * high, self.CAP)
        return w

    def _daily_plan(self):
        """แผนของวันนี้: เป้าจำนวนหุ้นแต่ละตัว และข้อมูลที่ on_data ต้องใช้"""
        index = self.handler.get_historical_data("SET50", self.HISTORY)
        if len(index) < self.FIT_DAYS + 2:
            return {}                       # ไม่มีข้อมูลย้อนหลัง (เช่นตอน CI dry-run) ไม่เทรดอะไร
        holdings = self.handler.get_all_stocks_info()
        cash = self.handler.get_cash_balance()
        # แผนขึ้นกับวันที่ เงินสด และหุ้นที่ถือ ถ้ายังเหมือนเดิมก็ใช้แผนที่คำนวณไว้แล้ว
        key = (index[-1]["Date"], round(cash, 2), tuple(sorted((s["Symbol"], s["Actual Volume"]) for s in holdings)))
        if key in self._plans:
            return self._plans[key]

        dates = [b["Date"] for b in index]
        pos = {d: i for i, d in enumerate(dates)}
        closes = np.full((len(dates), len(self.UNIVERSE)), np.nan)
        opens = np.full_like(closes, np.nan)
        for j, sym in enumerate(self.UNIVERSE):
            for b in self.handler.get_historical_data(sym, self.HISTORY):
                i = pos.get(b["Date"])
                if i is not None:
                    closes[i, j], opens[i, j] = b["Close"], b["Open"]
        idx = np.array([b["Close"] for b in index], dtype=float)
        last = closes[-1]

        start = self._start_date(dates[-1])
        day = sum(d >= start for d in dates) + 1       # วันนี้เป็นวันที่เท่าไหร่ (ข้อมูลมีถึงเมื่อวาน)
        fit_day = max(r for r in self.REBAL_DAYS if r <= day)
        cut = len(dates) - (day - fit_day)  # ใช้ข้อมูลถึงวันก่อน fit_day (รุ่นนี้ fit ทุกวัน = ถึงเมื่อวาน)
        w = self._weights(closes[:cut], idx[:cut], dates[cut - 1])
        if self.LAM and w.sum() > 0:        # เอียงตามโมเมนตัม: คะแนนสูงได้น้ำหนักเพิ่ม (ตัด z ไว้ที่ +-3)
            score = self._momentum_score(closes[:cut], opens[:cut])
            good = ~np.isnan(score)
            z = np.zeros_like(w)
            if good.sum() > 5:
                z[good] = (score[good] - score[good].mean()) / (score[good].std() + 1e-12)
            w = self._capped(w * np.exp(self.LAM * np.clip(z, -3, 3)), self.CAP)
        if not np.isfinite(w).all() or w.sum() <= 0:
            return {}
        if self.TREND_DAYS:
            w = self._trend(w, closes)
        if self.STOP_DD:                    # ปิดอยู่: ตัดหุ้นที่ร่วงจากจุดสูงสุด 20 วัน ดูจากราคา ไม่ได้ดูต้นทุน lot (Kaminski & Lo 2014)
            with np.errstate(invalid="ignore"):
                hit = closes[-1] < (1 - self.STOP_DD) * np.nanmax(closes[-20:], axis=0)
            if hit.any() and (w * ~hit).sum() > 0:
                w = self._capped(w * ~hit, self.CAP)

        # มูลค่าพอร์ตด้วยราคาปิดเมื่อวาน
        nav = cash
        for s in holdings:
            j = self.UNIVERSE.index(s["Symbol"]) if s["Symbol"] in self.UNIVERSE else None
            nav += s["Actual Volume"] * last[j] if j is not None and not np.isnan(last[j]) else s["Market Value"]
        # วันนี้ลงทุนกี่ %: ตัวคุม DD ทำงาน = 85% ไม่งั้น 90-99% ตาม DD ของ SET50 นับจากวันแรก
        guard = self._drawdown_guard(index, start)
        exposure = self.GUARD_EXPOSURE if guard else self.EXPOSURE
        if self.EXPO_MIN and not guard:
            exposure = self.EXPO_MIN + (self.EXPOSURE - self.EXPO_MIN) * min(1.0, self._bench_dd(index, start) / self.EXPO_DD_FULL)
        targets = {}
        for j, sym in enumerate(self.UNIVERSE):
            if np.isnan(last[j]) or last[j] <= 0:
                continue
            targets[sym] = int(round(w[j] * exposure * nav / last[j] / 100)) * 100   # ปัดเป็นหลัก 100 หุ้น
        if self.TRADE_RATE < 1 and day > 1 and not guard:   # ขยับแค่บางส่วนของระยะห่าง (Garleanu & Pedersen 2013)
            held = {s["Symbol"]: s["Actual Volume"] for s in holdings}
            for sym, t in targets.items():
                if t > 0:                   # ตัวที่เป้าเป็น 0 ยังขายทิ้งทั้งหมด
                    h = held.get(sym, 0)
                    targets[sym] = int(round((h + self.TRADE_RATE * (t - h)) / 100)) * 100
        if self.MAX_TICK_COST and day > 1 and not guard:  # ปิดอยู่
            held = {s["Symbol"]: s["Actual Volume"] for s in holdings}
            for j, sym in enumerate(self.UNIVERSE):
                if targets.get(sym, 0) > 0 and self._tick(last[j]) / last[j] > self.MAX_TICK_COST:
                    targets[sym] = held.get(sym, 0)
        refill = cash - (1 - exposure * w.sum()) * nav > 0.02 * nav   # เงินสดเหลือมากกว่าที่แผนตั้งใจเก็บเกิน 2%
        # trade = วันนี้เป็นวันคำนวณน้ำหนักใหม่ (รุ่นนี้เป็นจริงทุกวัน)
        plan = {"targets": targets, "nav": nav, "guard": guard, "refill": refill,
                "trade": day == fit_day or bool(self.TREND_DAYS),
                "day": day, "prev_close": {s: float(last[j]) for j, s in enumerate(self.UNIVERSE) if not np.isnan(last[j])}}
        self._plans.clear()
        self._plans[key] = plan
        return plan

    def _trend(self, w, closes):
        """ปิดอยู่ (TREND_DAYS = 0, รอบ 27): ถือเฉพาะหุ้นที่ผลตอบแทน TREND_DAYS วันถึงเมื่อวานเป็นบวก
        A = ตัวที่ขาลงเป็นเงินสด แต่ลงทุนอย่างน้อย TREND_FLOOR · B = เกลี่ยน้ำหนักให้ตัวขาขึ้นจนครบ 100%
        ส่วนที่ติดเพดาน 20% เกลี่ยให้ตัวอื่นตามสัดส่วน"""
        n = self.TREND_DAYS
        with np.errstate(invalid="ignore", divide="ignore"):
            up = closes[-1] / closes[-1 - n] - 1 > 0 if len(closes) > n else np.ones(len(w), bool)
        x = w * up
        total = 1.0
        if self.TREND_MODE == "A":
            if x.sum() >= self.TREND_FLOOR:
                return x
            total = self.TREND_FLOOR
        y = self._capped(x, self.CAP / total) * total if x.sum() > 0 else np.zeros_like(w)
        rest, short = w * ~up, total - y.sum()
        return y + short * rest / rest.sum() if short > 1e-9 and rest.sum() > 0 else y

    @staticmethod
    def _rank(x):
        # อันดับแปลงเป็น 0-1 ข้ามตัวที่เป็น NaN
        out = np.full_like(x, np.nan)
        ok = ~np.isnan(x)
        if ok.sum() > 1:
            out[ok] = x[ok].argsort().argsort() / (ok.sum() - 1)
        return out

    def _momentum_score(self, closes, opens):
        """คะแนนโมเมนตัม = ค่าเฉลี่ยอันดับของ ผลตอบแทน 40 วัน, ผลตอบแทน 12 เดือนไม่นับเดือนล่าสุด
        และผลรวมการขึ้นระหว่างวัน 60 วัน (log ของราคาปิด/ราคาเปิด)"""
        n = len(closes)
        nan = np.full(closes.shape[1], np.nan)
        mom40 = closes[-1] / closes[-41] - 1 if n > 41 else nan
        mom12_1 = closes[-21] / closes[-251] - 1 if n > 251 else nan
        intra60 = np.log(closes[-60:] / opens[-60:]).sum(axis=0) if n >= 60 else nan   # ขาดข้อมูลวันไหนจะได้ NaN
        ranks = np.vstack([self._rank(mom40), self._rank(mom12_1), self._rank(intra60)])
        cnt = (~np.isnan(ranks)).sum(axis=0)
        return np.where(cnt > 0, np.nansum(ranks, axis=0) / np.maximum(cnt, 1), np.nan)

    def _start_date(self, today):
        """วันที่ 1 ของพอร์ต: ช่วงแข่งใช้ COMPETITION_START · ก่อนแข่ง (ซ้อมใน notebook) ใช้วันที่ซื้อ lot แรกสุด"""
        if today >= self.COMPETITION_START:
            return self.COMPETITION_START
        oldest = None
        for s in self.handler.get_all_stocks_info():
            for lot in self.handler.get_stock_by_symbol(s["Symbol"]):
                if oldest is None or lot.buy_time < oldest:
                    oldest = lot.buy_time
        if oldest is None:
            return self.COMPETITION_START
        # engine เก็บ buy_time เป็น UTC epoch ของเวลา tick ไทย (Order.tick_timestamp)
        return datetime.fromtimestamp(oldest, tz=self.BKK).strftime("%Y-%m-%d")

    @staticmethod
    def _bench_dd(index, start):
        """DD สูงสุดของ SET50 (%) นับจากราคาปิดวันที่ 1 ถึงราคาปิดเมื่อวาน"""
        peak, dd = None, 0.0
        for b in index:
            if b["Date"] < start:
                continue
            peak = b["Close"] if peak is None or b["Close"] > peak else peak
            dd = max(dd, (peak - b["Close"]) / peak * 100)
        return dd

    def _drawdown_guard(self, index, start):
        """ตัวคุม DD: ทำงานเมื่อ DD ของพอร์ตถึงเมื่อวาน >= GUARD_MIN_DD % และ >= GUARD_RATIO เท่าของ DD ของ SET50"""
        port_dd = self.handler.get_portfolio_info().get("Previous Day Max DD (%)") or 0.0
        if port_dd < self.GUARD_MIN_DD:
            return False
        peak, bench_dd = None, 0.0
        for b in index:
            if b["Date"] < start:
                continue
            peak = b["Close"] if peak is None or b["Close"] > peak else peak
            bench_dd = max(bench_dd, (peak - b["Close"]) / peak * 100)
        return port_dd >= self.GUARD_RATIO * bench_dd

    # --------------------------------------------------------------- ส่งคำสั่ง (ทุก tick)
    def _update_quote(self, price, day=None):
        """เดาว่าไม้ล่าสุดเกิดฝั่งไหน (tick test): ราคาขึ้น = เกิดที่ offer, ราคาลง = เกิดที่ bid, เท่าเดิม = ฝั่งเดิม"""
        if self.prev_px is None or price == self.prev_px:
            if self.bid is None:
                self.bid, self.ask = price, price + self._tick(price, day)
        elif price > self.prev_px:
            self.ask, self.bid = price, price - self._tick(price, day)
        else:
            self.bid, self.ask = price, price + self._tick(price, day)
        self.prev_px = price

    def on_data(self, bar):
        if not self.plan:
            return
        price = bar["Close"]
        ts = bar["Timestamp"]
        day = ts[:10]
        self._update_quote(price, day)
        if ts == self.last_ts:              # tick เวลาเดียวกันทำแค่ครั้งเดียว
            return
        self.last_ts = ts
        hhmm = ts[11:16]
        spread = self.DAY1_SPREAD and self.plan.get("day") == 1
        start = self.DAY1_STEPS[0][0] if spread else self.START
        if hhmm < start or hhmm >= self.STOP or self.LUNCH_FROM <= hhmm < self.LUNCH_TO:
            return
        symbol = bar["ShareCode"]
        target = self.plan["targets"].get(symbol)
        if target is None:
            return
        if spread:                          # วันแรก: เป้าสะสมตามช่วงเวลาใน DAY1_STEPS
            frac = [self.TRANCHE if f is None else f for t, f in self.DAY1_STEPS if hhmm >= t][-1]
            target = max(100, int(round(frac * target / 100)) * 100) if target > 0 else 0
        if self.symbol is None:
            # tick แรกของวันของหุ้นตัวนี้: ตัดสินว่าวันนี้ต้องเทรดตัวนี้ไหม
            # (ห่างเป้าเกิน BAND, ตัวใหม่, ตัวที่ต้องขายทิ้ง, มีเงินเหลือให้ซื้อเติม หรือตัวคุม DD สั่งให้ขายลง)
            self.symbol = symbol
            self.held_start = self.handler.get_total_stock_volume_by_symbol(symbol)
            change = abs(target - self.held_start) * self.plan["prev_close"][symbol]
            p = self.plan
            self.active = ((p["trade"] and (change >= self.BAND * p["nav"] or (self.held_start == 0 and target > 0)
                                            or (target == 0 and self.held_start > 0)
                                            or (p["refill"] and target > self.held_start)))
                           or (p["guard"] and target < self.held_start)
                           or (self.REFILL_DAILY and p["refill"] and not p["guard"] and target > self.held_start))
        held = self.handler.get_total_stock_volume_by_symbol(symbol)
        orders = self.handler.get_open_orders(symbol)
        minute = int(hhmm[:2]) * 60 + int(hhmm[3:])
        late, aggress = hhmm >= self.LATE, hhmm >= self.AGGRESS or spread

        if orders:
            # คำสั่งที่ยังค้าง (มีแต่แบบ 0.2.6; บน 0.2.7 ทุกคำสั่งเป็น IOC)
            # ราคาวิ่งหนีและค้างเกิน REPRICE_MIN นาทีให้ยกเลิก ช่วงท้ายวันยกเลิกแล้วส่ง market แทน
            o = orders[0]
            partly = o["Volume"] < self.order_vol
            want = self._quote(o["Side"], price, aggress, day)
            away = (o["Side"] == "Buy" and o["Price"] < want) or (o["Side"] == "Sell" and o["Price"] > want)
            stale = minute - (self.order_minute or minute) >= self.REPRICE_MIN
            if not (late or (away and stale and (not partly or self.requotes < self.MAX_REQUOTES))):
                return
            if partly:
                self.requotes += 1
            self.handler.cancel_all_orders(symbol)
            if not late:
                return
            held = self.handler.get_total_stock_volume_by_symbol(symbol)

        if not self.active:
            return
        diff = target - held
        if diff and not late and not self._dip_ok("Buy" if diff > 0 else "Sell", price):
            return                          # รอจังหวะที่ไม้ล่าสุดอยู่ฝั่งที่เราจะเอา (ช่วงท้ายวันไม่รอ)
        if diff > 0:
            # ซื้อได้ไม่เกินที่ตลาดขายหุ้นตัวนี้ไปแล้ววันนี้ (กติกา engine) และไม่เกินเงินสดที่มี
            cap = (self.handler.cum_sell_volume - max(0, held - self.held_start)) // 100 * 100
            affordable = int(self.handler.get_cash_balance() / ((price + self._tick(price, day)) * (1 + self.FEE)) // 100 * 100)
            vol = int(min(diff, cap, affordable))
            if vol >= 100:
                self._send(vol, self._quote("Buy", price, aggress, day), "Buy", symbol, late, minute)
        elif diff < 0:
            # ขายได้ไม่เกินที่ตลาดซื้อหุ้นตัวนี้ไปแล้ววันนี้
            cap = (self.handler.cum_buy_volume - max(0, self.held_start - held)) // 100 * 100
            px = price - self._tick(price, day, down=True) if late else self._quote("Sell", price, aggress, day)
            vol = int(min(-diff, cap))
            if vol >= 100:
                self._send(vol, px, "Sell", symbol, late, minute)

    def _dip_ok(self, side, price):
        """0.2.7 ให้ราคาล่าสุด +-1 ช่องเสมอ ถ้าไม้ล่าสุดเกิดที่ bid แล้วเราซื้อ จะจ่ายเท่า offer จริงพอดี
        แต่ถ้าไม้ล่าสุดเกิดที่ offer จะจ่ายแพงกว่า offer อีก 1 ช่อง เลยรอจังหวะ (ขายก็กลับกัน)
        แยกฝั่งด้วย tick test ของ Lee & Ready 1991"""
        return self.EXEC != "dip" or (price <= self.bid if side == "Buy" else price >= self.ask)

    def _quote(self, side, price, aggress, day=None):
        if self.EXEC in ("cross", "dip"):   # 0.2.7 limit ได้หุ้นเมื่อราคาล่าสุด +-1 ช่องไม่แย่กว่าที่ตั้ง จึงตั้งข้ามไป 1 ช่อง (จ่ายเท่า market)
            step = self._tick(price, day) if side == "Buy" else -self._tick(price, day, down=True)
            return round(price + step, 2)
        if aggress:                         # แบบ 0.2.6 (ไม่ได้ใช้แล้ว)
            return price
        return self.bid if side == "Buy" else self.ask

    def _send(self, vol, price, side, symbol, late, minute):
        # ช่วงท้ายวันส่ง market นอกนั้นส่ง limit
        if late:
            self.handler.create_order_at_market(vol, side, symbol)
            return
        res = self.handler.create_order_to_limit(vol, price, side, symbol)
        if "successfully" in str(res):
            self.order_minute, self.order_vol = minute, vol
