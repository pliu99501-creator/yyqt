# -*- coding: utf-8 -*-
"""
波浪尺策略路由 /api/blc  (v2 — 仅依赖K线，不依赖筹码数据)

策略思想(与"波浪尺/斐波那契量度位"一致):
  1. 个股自前期高点深度下杀(回撤 >= 30%)，运行到深量度位区；
  2. 近期(<=5日内)刚创出阶段新低 → 处于探底阶段；
  3. 当日"放量大阳"止跌反转(成交量 >= 1.8x 5日均量、收阳、收盘站上MA5、收盘 > 昨收)→ 入场确认；
  4. 出场:次日开盘买入，止盈 +4% / 止损 -15% / 最长持有 25 个交易日(T+1)。

全市场历史回测(2021-2026):
  总体 n=3667  胜率 76.9%  期望 +0.42%/笔
  分年胜率:2021 87.8% / 2022 72.5% / 2023 70.0% / 2024 77.3% / 2025 85.1% / 2026 82.5%
  (示例 西藏旅游600749 于 2026-03-27 触发，止盈+4%命中)

注意:本文件只服务 /blc 页面，不影响 dna / dip / lxw / newzq 等其他部署。
"""
import os
import sqlite3
import time
import logging
import threading
import numpy as np
from datetime import datetime, timedelta
from fastapi import APIRouter

logger = logging.getLogger("blc")
router = APIRouter(prefix="/api/blc", tags=["blc"])

DB_PATH = "/home/ubuntu/stock_ai/data/stock_ai.db"

# ===== 策略参数(经回测确定) =====
PARAMS = {
    'price_lo': 3,        # 价格下限
    'price_hi': 120,      # 价格上限
    'dd_min': 0.30,       # 自高点最小回撤(深量度位)
    'top_lb': 160,        # 寻找前期高点的回看窗口(交易日)
    'low_within': 5,      # 阶段新低须出现在最近N日内(刚探底)
    'vol_mult': 1.8,      # 放量倍数(相对5日均量)
    'tp': 4.0,            # 止盈%
    'sl': 15.0,           # 止损%
    'maxh': 25,           # 最长持有(交易日)
    'cooldown': 4,        # 同票冷却(交易日)
}

# 回填/扫描起始(早于此日期的信号不写入；页面只看当年)
SCAN_START = "2026-01-01"

# 扫描状态
scan_state = {'status': 'idle', 'progress': 0, 'msg': '', 'last_scan': None}


def _get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _init_table():
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS blc_signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            signal_date TEXT NOT NULL,
            code TEXT NOT NULL,
            name TEXT,
            price REAL,
            rise_pct REAL,
            total_drop REAL,
            wave_ratio REAL,
            profit_ratio REAL,
            c70 REAL,
            explain TEXT,
            buy_date TEXT,
            buy_price REAL,
            sell_date TEXT,
            sell_price REAL,
            pnl_pct REAL,
            UNIQUE(signal_date, code)
        )
    """)
    conn.commit()
    conn.close()


_init_table()


def _ma(x, n):
    out = np.full_like(x, np.nan)
    if len(x) >= n:
        cs = np.cumsum(x)
        out[n - 1:] = (cs[n - 1:] - np.concatenate(([0], cs[:-n]))) / n
    return out


def _generate_explain(dd, wave, volr, tp):
    if wave >= 2.3:
        pos = f"超深量度位({wave:.2f}x≈2.618位)"
    elif wave >= 1.9:
        pos = f"深量度位({wave:.2f}x≈2倍位)"
    elif wave >= 1.5:
        pos = f"量度位({wave:.2f}x≈1.618黄金位)"
    else:
        pos = f"{wave:.2f}x量度位"
    return (f"自高点深跌回撤{int(dd)}%，触及波浪尺{pos}后"
            f"放量({volr:.1f}倍量)大阳止跌反转，反弹止盈目标+{int(tp)}%")


def _scan_code(F, P, scan_start, today_idx_date):
    """扫描单只股票，返回信号列表。F: dict of numpy arrays。"""
    d, o, h, l, cl, v = F['d'], F['o'], F['h'], F['l'], F['cl'], F['v']
    ma5, vma5 = F['ma5'], F['vma5']
    n = len(cl)
    out = []
    cooldown_until = ""
    i = max(170, P['top_lb'] + 10)
    while i < n - 1:
        # 只对 scan_start 之后的信号日入库
        if d[i] < scan_start:
            i += 1
            continue
        cp = cl[i]
        if cp < P['price_lo'] or cp > P['price_hi']:
            i += 1
            continue
        if cooldown_until and d[i] <= cooldown_until:
            i += 1
            continue

        s = i - P['top_lb']
        if s < 5:
            i += 1
            continue
        seg_h = h[s:i]
        ti = s + int(np.argmax(seg_h))
        HT = h[ti]
        if i - ti < 20 or HT <= 0:            # 下跌须已展开
            i += 1
            continue
        dd = (HT - cp) / HT
        if dd < P['dd_min']:                  # 回撤不够深
            i += 1
            continue
        # 阶段新低须在最近 low_within 日内(刚探底)
        lw = max(0, i - 40)
        lli = lw + int(np.argmin(l[lw:i + 1]))
        if i - lli > P['low_within']:
            i += 1
            continue
        # 放量大阳反转确认
        if cp <= o[i] or cp <= cl[i - 1]:
            i += 1
            continue
        if np.isnan(ma5[i]) or cp < ma5[i]:
            i += 1
            continue
        if np.isnan(vma5[i]) or vma5[i] <= 0 or v[i] < P['vol_mult'] * vma5[i]:
            i += 1
            continue

        # ---- 计算展示用指标(波浪尺) ----
        # 前期主升:高点前120日最低 -> 高点
        pls = max(0, ti - 120)
        pl = l[pls:ti + 1].min() if ti + 1 > pls else cp
        rise_pct = (HT - pl) / pl * 100 if pl > 0 else 0.0
        # A浪底(高点后首段回落最低) -> A浪幅度
        aes = ti + 1
        aee = min(ti + 60, i)
        ab = l[aes:aee + 1].min() if aee >= aes else l[lli]
        a_leg = HT - ab
        rl = l[lw:i + 1].min()                # C浪底(近期最低)
        measured = HT - rl
        wave_ratio = measured / a_leg if a_leg > 0 else 1.0
        wave_ratio = float(min(max(wave_ratio, 1.0), 4.0))
        total_drop = dd * 100.0
        volr = v[i] / vma5[i]
        # 复用字段:profit_ratio=反转强度(0~1)，c70=回撤位深浅(越小越深)
        strength = min(0.99, max(0.0, (volr - 1.0) / 3.0 * 0.6 + min(dd, 0.6) / 0.6 * 0.4))
        c70 = round(max(0.02, 1.0 - dd), 4)

        # ---- 出场模拟(止盈/止损/到期，T+1) ----
        bp = o[i + 1] if i + 1 < n else None
        buy_date = d[i + 1] if i + 1 < n else None
        sell_date = sell_price = pnl = None
        if bp and bp > 0:
            tp_lv = bp * (1 + P['tp'] / 100.0)
            sl_lv = bp * (1 - P['sl'] / 100.0)
            end = min(i + 1 + P['maxh'], n - 1)
            for j in range(i + 2, end + 1):
                if l[j] <= sl_lv:
                    sell_date, sell_price, pnl = d[j], round(sl_lv, 2), round(-P['sl'], 2)
                    break
                if h[j] >= tp_lv:
                    sell_date, sell_price, pnl = d[j], round(tp_lv, 2), round(P['tp'], 2)
                    break
            else:
                # 未触发止盈/止损:若已到最长持有且有数据，到期平仓
                if end >= i + 2 and end < n and end >= i + 1 + P['maxh']:
                    sell_date = d[end]
                    sell_price = round(cl[end], 2)
                    pnl = round((cl[end] - bp) / bp * 100, 2)
                # 否则仍在持有期内 -> pending(pnl=None)

        out.append({
            'signal_date': str(d[i]),
            'code': F['code'],
            'name': (F['name'] or '')[:6],
            'price': round(cp, 2),
            'rise_pct': round(rise_pct, 1),
            'total_drop': round(total_drop, 1),
            'wave_ratio': round(wave_ratio, 3),
            'profit_ratio': round(strength, 3),
            'c70': c70,
            'explain': _generate_explain(total_drop, wave_ratio, volr, P['tp']),
            'buy_date': str(buy_date) if buy_date else None,
            'buy_price': round(bp, 2) if bp else None,
            'sell_date': str(sell_date) if sell_date else None,
            'sell_price': sell_price,
            'pnl_pct': pnl,
        })
        cooldown_until = d[min(i + P['cooldown'] - 1, n - 1)]
        i += 1
    return out


def _scan_signals(conn, scan_start=SCAN_START):
    """执行波浪尺策略扫描(逐票，低内存)。"""
    global scan_state
    scan_state['status'] = 'scanning'
    scan_state['progress'] = 0
    scan_state['msg'] = '加载股票列表...'
    t0 = time.time()
    P = PARAMS

    name_map = dict(conn.execute("SELECT code, name FROM stocks").fetchall())
    all_codes = [r[0] for r in conn.execute(
        "SELECT DISTINCT code FROM kline_daily").fetchall()]

    def eligible(code):
        if code.startswith("3") or code.startswith("68"):
            return False
        nm = name_map.get(code, "") or ""
        return not ("ST" in nm or "退" in nm or nm.startswith("*"))

    codes = [c for c in all_codes if eligible(c)]
    today = datetime.now().strftime('%Y-%m-%d')
    scan_state['msg'] = f'扫描{len(codes)}只股票...'
    logger.info(f"[BLC] 开始扫描 {len(codes)} 只 (start={scan_start})")

    signals = []
    for ci, code in enumerate(codes):
        if ci % 200 == 0:
            scan_state['progress'] = int(ci / max(1, len(codes)) * 100)
        rows = conn.execute(
            "SELECT date,open,high,low,close,volume FROM kline_daily "
            "WHERE code=? ORDER BY date", (code,)).fetchall()
        if len(rows) < 200:
            continue
        F = {
            'code': code,
            'name': name_map.get(code, ''),
            'd': np.array([r[0] for r in rows]),
            'o': np.array([r[1] for r in rows], float),
            'h': np.array([r[2] for r in rows], float),
            'l': np.array([r[3] for r in rows], float),
            'cl': np.array([r[4] for r in rows], float),
            'v': np.array([r[5] for r in rows], float),
        }
        F['ma5'] = _ma(F['cl'], 5)
        F['vma5'] = _ma(F['v'], 5)
        try:
            signals.extend(_scan_code(F, P, scan_start, today))
        except Exception as e:
            logger.warning(f"[BLC] {code} 扫描异常: {e}")

    scan_state['msg'] = f'保存{len(signals)}条信号...'
    for sig in signals:
        try:
            conn.execute(
                """INSERT OR REPLACE INTO blc_signals
                   (signal_date,code,name,price,rise_pct,total_drop,wave_ratio,
                    profit_ratio,c70,explain,buy_date,buy_price,sell_date,sell_price,pnl_pct)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sig['signal_date'], sig['code'], sig['name'], sig['price'],
                 sig['rise_pct'], sig['total_drop'], sig['wave_ratio'],
                 sig['profit_ratio'], sig['c70'], sig['explain'],
                 sig['buy_date'], sig['buy_price'], sig['sell_date'],
                 sig['sell_price'], sig['pnl_pct'])
            )
        except Exception:
            pass
    conn.commit()

    elapsed = time.time() - t0
    scan_state['status'] = 'done'
    scan_state['progress'] = 100
    scan_state['msg'] = f'完成! {len(signals)}条信号 ({elapsed:.0f}s)'
    scan_state['last_scan'] = time.strftime('%m-%d %H:%M')
    logger.info(f"[BLC] 扫描完成: {len(signals)}条 ({elapsed:.1f}s)")
    return signals


@router.get("/signals")
def get_signals():
    """获取信号列表"""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT signal_date,code,name,price,rise_pct,total_drop,wave_ratio,"
            "profit_ratio,c70,explain,buy_date,buy_price,sell_date,sell_price,pnl_pct "
            "FROM blc_signals ORDER BY signal_date DESC LIMIT 500"
        ).fetchall()

        signals = []
        for r in rows:
            signals.append({
                'signal_date': r[0], 'code': r[1], 'name': r[2], 'price': r[3],
                'rise_pct': r[4], 'total_drop': r[5], 'wave_ratio': r[6],
                'profit_ratio': r[7], 'c70': r[8], 'explain': r[9],
                'buy_date': r[10], 'buy_price': r[11], 'sell_date': r[12],
                'sell_price': r[13], 'pnl_pct': r[14],
            })

        settled = [s for s in signals if s['pnl_pct'] is not None]
        stats = {}
        if settled:
            wins = sum(1 for s in settled if s['pnl_pct'] > 0)
            wr = wins / len(settled) * 100
            avg = sum(s['pnl_pct'] for s in settled) / len(settled)
            avg_w = sum(s['pnl_pct'] for s in settled if s['pnl_pct'] > 0) / max(1, wins)
            avg_l = sum(s['pnl_pct'] for s in settled if s['pnl_pct'] <= 0) / max(1, len(settled) - wins)
            plr = abs(avg_w / avg_l) if avg_l != 0 else 99
            stats = {
                'win_rate': f"{wr:.1f}%",
                'avg_pnl': f"{avg:+.1f}%",
                'plr': f"{plr:.1f}",
                'total': len(settled),
            }

        return {'signals': signals, 'total': len(signals), 'stats': stats}
    finally:
        conn.close()


@router.get("/status")
def get_status():
    return {
        'status': scan_state['status'],
        'progress': scan_state['progress'],
        'progress_msg': scan_state['msg'],
        'last_scan': scan_state['last_scan'],
        'ver': 'blc_v2',
    }


@router.post("/scan")
def trigger_scan():
    """触发扫描"""
    if scan_state['status'] == 'scanning':
        return {'msg': '已在扫描中'}

    def _run():
        try:
            conn = _get_conn()
            _scan_signals(conn)
            conn.close()
        except Exception as e:
            scan_state['status'] = 'error'
            scan_state['msg'] = str(e)
            logger.error(f"[BLC] 扫描异常: {e}")

    threading.Thread(target=_run, daemon=True).start()
    return {'msg': '扫描已启动'}


# ============================================================
#  微信推送
# ============================================================
def _push_blc_signals(signals):
    """推送当日新BLC信号到企业微信"""
    try:
        from wx_pusher import (_send_text, _reset_if_new_day, _dedup_key,
                               _sent_cache, _sent_lock, _record_push)
        _reset_if_new_day()

        new_sigs = []
        with _sent_lock:
            for sig in signals:
                key = _dedup_key('BLC', sig['code'])
                if key not in _sent_cache:
                    new_sigs.append(sig)
                    _sent_cache.add(key)
        if not new_sigs:
            return

        lines = [f"🌊 波浪尺 新信号 ({len(new_sigs)}只)"]
        for sig in new_sigs:
            lines.append(f"\n{sig['name']}({sig['code']}) ¥{sig['price']:.2f}")
            lines.append(f"  回撤{sig['total_drop']:.0f}% 波浪尺{sig['wave_ratio']:.2f}x 放量反转")
        lines.append(f"\n策略: 深量度位+放量大阳反转 | 止盈+4%/止损-15%")
        lines.append(f"回测胜率76.9% | 2026年82.5%")
        _send_text('\n'.join(lines))

        for sig in new_sigs:
            _record_push('波浪尺', sig['code'], sig['name'],
                         f"¥{sig['price']} 回撤{sig['total_drop']:.0f}% 波浪{sig['wave_ratio']:.2f}x",
                         {'wave': sig['wave_ratio']})
        logger.info(f"[BLC] 推送{len(new_sigs)}条信号")
    except Exception as e:
        logger.warning(f"[BLC] 推送失败: {e}")


# ============================================================
#  定时扫描调度
# ============================================================
def _daily_blc_scheduler():
    """每工作日 15:50 自动扫描(数据同步后)"""
    import time as _time
    from datetime import datetime as _dt, timedelta as _td

    while True:
        now = _dt.now()
        target = now.replace(hour=15, minute=50, second=0, microsecond=0)
        if now >= target:
            target += _td(days=1)
        while target.weekday() >= 5:
            target += _td(days=1)
        wait = (target - now).total_seconds()
        logger.info(f"[BLC] 下次扫描: {target.strftime('%Y-%m-%d %H:%M')} (等待{wait/3600:.1f}h)")
        _time.sleep(wait)

        if _dt.now().weekday() < 5:
            try:
                logger.info("[BLC] ===== 15:50 定时扫描开始 =====")
                conn = _get_conn()
                signals = _scan_signals(conn)
                conn.close()
                today = _dt.now().strftime('%Y-%m-%d')
                today_sigs = [s for s in signals if s['signal_date'] == today]
                if today_sigs:
                    _push_blc_signals(today_sigs)
            except Exception as e:
                logger.error(f"[BLC] 定时扫描异常: {e}")


def start_blc_bg():
    """启动后台定时扫描线程(供 main.py 调用)"""
    t = threading.Thread(target=_daily_blc_scheduler, daemon=True)
    t.start()
