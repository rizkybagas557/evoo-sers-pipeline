"""
src/split_manager.py
Stage 3: Manajemen file split data untuk pipeline EVOO SERS.

Konvensi nama file (program vs skripsi):
  split_task3a.json        = split_minyak_murni.json   (Task 3A)
  split_120vials_base.json = split_deteksi_biner.json  (Task 1, 2A, 6)
  split_mixture_base.json  = tidak ada di skripsi       (Task 2B, 4 jurnal)
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ── HELPER ───────────────────────────────────────────────────────────────────

def _extract_oil_code(vial_id: str) -> str:
    """Ekstrak oil_code dari vial_id (token sebelum '_' pertama)."""
    return vial_id.split('_')[0]


# ── FUNGSI 1: SPLIT TASK 3A ──────────────────────────────────────────────────

def create_split_task3a(metadata_path=None, save_path=None) -> dict:
    """Buat split deterministik leksikografis untuk 35 vial murni Task 3A.

    Nama skripsi: split_minyak_murni.json

    Metode: stratified manual deterministik tanpa random seed —
    reprodusibel 100% dari urutan leksikografis vial_id.

    Prosedur:
      1. Filter 35 vial murni (conc_pct == 0)
      2. Urutkan vial_id leksikografis ascending per kelas
      3. Kelas minor 5 vial (CO, KO, SO, TR, PO): vial pertama -> test
      4. EVOOB 10 vial: dua vial pertama -> test
      5. Test set terjamin: EVOOB_A, EVOOB_B, CO_A, KO_A, SO_A, TR_A, PO_A
      6. Sisa 28 vial -> train

    Parameters
    ----------
    metadata_path : Path, optional
        Default: config.METADATA_PATH
    save_path : Path, optional
        Default: config.SPLITS_DIR / "split_task3a.json"

    Returns
    -------
    dict
        {vial_id: "train" | "test"}
    """
    # Nama skripsi: split_minyak_murni.json
    if metadata_path is None:
        metadata_path = config.METADATA_PATH
    if save_path is None:
        save_path = config.SPLITS_DIR / "split_task3a.json"

    df = pd.read_csv(metadata_path)
    df_murni = df[df['conc_pct'] == 0].copy()
    df_murni['oil_code'] = df_murni['vial_id'].apply(_extract_oil_code)

    split_dict = {}
    oil_classes = sorted(df_murni['oil_code'].unique())

    for oil_code in oil_classes:
        vials = sorted(
            df_murni[df_murni['oil_code'] == oil_code]['vial_id'].unique()
        )
        n_test = 2 if oil_code == 'EVOOB' else 1
        test_set = set(vials[:n_test])
        for v in vials:
            split_dict[v] = 'test' if v in test_set else 'train'

    # Simpan
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(split_dict, f, indent=2)

    # Ringkasan
    total       = len(split_dict)
    n_train     = sum(1 for s in split_dict.values() if s == 'train')
    n_test      = sum(1 for s in split_dict.values() if s == 'test')
    test_vials  = sorted(v for v, s in split_dict.items() if s == 'test')
    n_classes   = len({_extract_oil_code(v) for v in test_vials})

    print("=== SPLIT TASK 3A (split_minyak_murni.json) ===")
    print(f"  File        : {save_path.name}")
    print(f"  Total vial  : {total}  (target: 35)")
    print(f"  Train       : {n_train} vial")
    print(f"  Test        : {n_test} vial  (target: 7)")
    print(f"  Test vials  : {test_vials}")
    print(f"  Semua 6 kelas ada di test : {n_classes == 6}")
    print(f"  Tersimpan   : {save_path}")

    return split_dict


# ── FUNGSI 2: SPLIT 120 VIALS BASE ───────────────────────────────────────────

def create_split_120vials_base(metadata_path=None, save_path=None) -> dict:
    """Buat split GroupShuffleSplit untuk 120 vial — FILE MASTER Task 1, 2A, 6.

    Nama skripsi: split_deteksi_biner.json
    FILE MASTER: digunakan Task 1, 2A, 6

    Dataset 120 vial:
      - EVOOB murni 10 vial  : label_binary = 0
      - Campuran 110 vial    : label_binary = 1
      - DIKECUALIKAN         : 25 vial murni adulteran

    Verifikasi wajib: minimal 1 EVOOB murni di test set.
    Jika gagal: increment random_state dan ulangi (max +10).

    Parameters
    ----------
    metadata_path : Path, optional
    save_path : Path, optional

    Returns
    -------
    dict
        {vial_id: "train" | "test"}
    """
    # Nama skripsi: split_deteksi_biner.json
    # FILE MASTER: digunakan Task 1, 2A, 6
    if metadata_path is None:
        metadata_path = config.METADATA_PATH
    if save_path is None:
        save_path = config.SPLITS_DIR / "split_120vials_base.json"

    df = pd.read_csv(metadata_path)
    df['oil_code'] = df['vial_id'].apply(_extract_oil_code)

    # Filter 120 vial: EVOOB murni + campuran (kecualikan 25 murni adulteran)
    mask_evoob = (df['oil_code'] == 'EVOOB') & (df['conc_pct'] == 0)
    mask_camp  = df['conc_pct'] > 0
    df_120 = df[mask_evoob | mask_camp].copy()

    n_vials = df_120['vial_id'].nunique()
    assert n_vials == 120, f"Diharapkan 120 vial, ditemukan {n_vials}"

    evoob_vials = set(df_120[df_120['oil_code'] == 'EVOOB']['vial_id'].unique())

    # GroupShuffleSplit — increment random_state jika EVOOB tidak ada di test
    rs = config.SPLIT_RANDOM_STATE
    rs_used = None

    while True:
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=config.SPLIT_TEST_SIZE,
            random_state=rs
        )
        train_idx, test_idx = next(gss.split(
            df_120.index.values.reshape(-1, 1),
            df_120['label_binary'].values,
            groups=df_120['vial_id'].values
        ))

        test_vial_ids  = set(df_120.iloc[test_idx]['vial_id'].unique())
        evoob_in_test  = test_vial_ids & evoob_vials

        if evoob_in_test:
            rs_used = rs
            break

        rs += 1
        if rs > config.SPLIT_RANDOM_STATE + 10:
            raise RuntimeError(
                f"Tidak ditemukan EVOOB di test set setelah "
                f"mencoba random_state {config.SPLIT_RANDOM_STATE}–{rs}. "
                f"Tambah batas pencarian atau periksa data."
            )

    train_vial_ids = set(df_120.iloc[train_idx]['vial_id'].unique())

    split_dict = {}
    for v in df_120['vial_id'].unique():
        split_dict[v] = 'train' if v in train_vial_ids else 'test'

    # Simpan
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(split_dict, f, indent=2)

    # Ringkasan
    n_train        = sum(1 for s in split_dict.values() if s == 'train')
    n_test         = sum(1 for s in split_dict.values() if s == 'test')
    n_evoob_test   = len(test_vial_ids & evoob_vials)
    n_camp_test    = len(test_vial_ids - evoob_vials)

    train_df   = df_120[df_120['vial_id'].isin(train_vial_ids)]
    lb_train   = train_df.groupby('vial_id')['label_binary'].first()
    n_lb0      = int((lb_train == 0).sum())
    n_lb1      = int((lb_train == 1).sum())
    ratio      = n_lb1 / n_lb0 if n_lb0 > 0 else float('inf')
    rs_note    = 'default' if rs_used == config.SPLIT_RANDOM_STATE else 'incremented'

    print("=== SPLIT 120 VIALS BASE (split_deteksi_biner.json) ===")
    print(f"  File                    : {save_path.name}")
    print(f"  Total vial              : {len(split_dict)}  (target: 120)")
    print(f"  Train                   : {n_train} vial  (target: ~96)")
    print(f"  Test                    : {n_test} vial  (target: ~24)")
    print(f"  EVOOB murni di test     : {n_evoob_test} vial  (harus >=1)")
    print(f"  Campuran di test        : {n_camp_test} vial")
    print(f"  random_state digunakan  : {rs_used}  ({rs_note})")
    print(f"  Imbalance training      : label_0={n_lb0} EVOOB, "
          f"label_1={n_lb1} campuran, rasio 1:{ratio:.1f}")
    print(f"  Tersimpan               : {save_path}")

    return split_dict


# ── FUNGSI 3: VERIFIKASI ─────────────────────────────────────────────────────

def verify_splits(splits_dir=None, metadata_path=None) -> bool:
    """Verifikasi anti-leakage kedua file split melalui 7 cek.

    Cek 1: split_task3a.json ada dan berisi 35 vial
    Cek 2: Test task3a = 7 vial persis, semua 6 kelas ada
    Cek 3: Tidak ada vial di train DAN test sekaligus (task3a)
    Cek 4: split_120vials_base.json ada dan berisi 120 vial
    Cek 5: Minimal 1 EVOOB murni di test set 120vials
    Cek 6: Tidak ada vial di train DAN test sekaligus (120vials)
    Cek 7: 25 vial murni adulteran tidak ada di split_120vials_base

    Parameters
    ----------
    splits_dir : Path, optional
    metadata_path : Path, optional

    Returns
    -------
    bool
        True jika semua 7 cek lulus.
    """
    if splits_dir is None:
        splits_dir = config.SPLITS_DIR
    if metadata_path is None:
        metadata_path = config.METADATA_PATH

    splits_dir = Path(splits_dir)
    df = pd.read_csv(metadata_path)
    df['oil_code'] = df['vial_id'].apply(_extract_oil_code)

    results = []

    def cek(n, desc, passed, detail=''):
        mark = 'OK  ' if passed else 'GAGAL'
        msg = f"  {mark}  CEK {n} -- {desc}"
        if not passed and detail:
            msg += f"\n         Detail: {detail}"
        print(msg)
        results.append(passed)

    print("=== VERIFIKASI ANTI-LEAKAGE (7 cek) ===")

    # CEK 1
    path3a = splits_dir / "split_task3a.json"
    if path3a.exists():
        with open(path3a) as f:
            s3a = json.load(f)
        cek(1, "split_task3a.json ada dan berisi 35 vial",
            len(s3a) == 35, f"ditemukan {len(s3a)} vial")
    else:
        cek(1, "split_task3a.json ada dan berisi 35 vial",
            False, "file tidak ditemukan")
        s3a = {}

    # CEK 2
    if s3a:
        expected = {'EVOOB_A', 'EVOOB_B', 'CO_A', 'KO_A', 'SO_A', 'TR_A', 'PO_A'}
        actual   = {v for v, s in s3a.items() if s == 'test'}
        cek(2, "Test task3a = 7 vial persis dan semua 6 kelas ada",
            actual == expected,
            f"ditemukan: {sorted(actual)}")
    else:
        cek(2, "Test task3a = 7 vial persis dan semua 6 kelas ada",
            False, "tidak dapat diperiksa")

    # CEK 3
    if s3a:
        train3a   = {v for v, s in s3a.items() if s == 'train'}
        test3a    = {v for v, s in s3a.items() if s == 'test'}
        overlap3a = train3a & test3a
        cek(3, "Tidak ada vial di train DAN test sekaligus (task3a)",
            len(overlap3a) == 0, f"overlap: {overlap3a}")
    else:
        cek(3, "Tidak ada vial di train DAN test sekaligus (task3a)",
            False, "tidak dapat diperiksa")

    # CEK 4
    path120 = splits_dir / "split_120vials_base.json"
    if path120.exists():
        with open(path120) as f:
            s120 = json.load(f)
        cek(4, "split_120vials_base.json ada dan berisi 120 vial",
            len(s120) == 120, f"ditemukan {len(s120)} vial")
    else:
        cek(4, "split_120vials_base.json ada dan berisi 120 vial",
            False, "file tidak ditemukan")
        s120 = {}

    # CEK 5
    if s120:
        evoob_murni = set(
            df[(df['oil_code'] == 'EVOOB') & (df['conc_pct'] == 0)]['vial_id'].unique()
        )
        test120        = {v for v, s in s120.items() if s == 'test'}
        evoob_in_test  = test120 & evoob_murni
        cek(5, "Minimal 1 EVOOB murni ada di test set 120vials",
            len(evoob_in_test) >= 1,
            f"EVOOB murni di test: {sorted(evoob_in_test)}")
    else:
        cek(5, "Minimal 1 EVOOB murni ada di test set 120vials",
            False, "tidak dapat diperiksa")

    # CEK 6
    if s120:
        train120    = {v for v, s in s120.items() if s == 'train'}
        test120     = {v for v, s in s120.items() if s == 'test'}
        overlap120  = train120 & test120
        cek(6, "Tidak ada vial di train DAN test sekaligus (120vials)",
            len(overlap120) == 0, f"overlap: {overlap120}")
    else:
        cek(6, "Tidak ada vial di train DAN test sekaligus (120vials)",
            False, "tidak dapat diperiksa")

    # CEK 7
    if s120:
        adulteran_murni = set(
            df[(df['oil_code'].isin(config.ADULTERANTS)) &
               (df['conc_pct'] == 0)]['vial_id'].unique()
        )
        found = adulteran_murni & set(s120.keys())
        cek(7, "25 vial murni adulteran TIDAK ada di split_120vials_base",
            len(found) == 0, f"ditemukan: {sorted(found)}")
    else:
        cek(7, "25 vial murni adulteran TIDAK ada di split_120vials_base",
            False, "tidak dapat diperiksa")

    all_pass = all(results)
    print()
    if all_pass:
        print("  SEMUA 7 CEK LULUS -- split siap untuk modeling")
    else:
        n_fail = sum(1 for r in results if not r)
        print(f"  {n_fail} CEK GAGAL -- periksa detail di atas")

    return all_pass


# ── FUNGSI 4: RINGKASAN ───────────────────────────────────────────────────────

def print_split_summary(splits_dir=None, metadata_path=None) -> None:
    """Cetak ringkasan lengkap kedua file split untuk dilaporkan sebagai ringkasan split.

    Menampilkan dua tabel:
      TABEL 1: split_task3a.json — distribusi vial per kelas minyak
      TABEL 2: split_120vials_base.json — distribusi EVOOB murni vs campuran
               + rasio imbalance di training set

    Parameters
    ----------
    splits_dir : Path, optional
    metadata_path : Path, optional
    """
    if splits_dir is None:
        splits_dir = config.SPLITS_DIR
    if metadata_path is None:
        metadata_path = config.METADATA_PATH

    splits_dir = Path(splits_dir)
    df = pd.read_csv(metadata_path)
    df['oil_code'] = df['vial_id'].apply(_extract_oil_code)

    print("=== RINGKASAN SPLIT -- UNTUK DOKUMENTASI PIPELINE ===")

    # TABEL 1
    with open(splits_dir / "split_task3a.json") as f:
        s3a = json.load(f)

    print()
    print("TABEL 1 -- split_task3a.json  (= split_minyak_murni.json)")
    print(f"  {'oil_code':<8}  {'train_vial':>12}  {'test_vial':>10}  test_ids")
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}  --------")

    oil_order = ['EVOOB', 'CO', 'KO', 'SO', 'TR', 'PO']
    t1_tr = t1_te = 0
    for oc in oil_order:
        sub   = {v: s for v, s in s3a.items() if _extract_oil_code(v) == oc}
        n_tr  = sum(1 for s in sub.values() if s == 'train')
        n_te  = sum(1 for s in sub.values() if s == 'test')
        names = sorted(v for v, s in sub.items() if s == 'test')
        print(f"  {oc:<8}  {n_tr:>12}  {n_te:>10}  {names}")
        t1_tr += n_tr
        t1_te += n_te
    print(f"  {'TOTAL':<8}  {t1_tr:>12}  {t1_te:>10}")

    # TABEL 2
    with open(splits_dir / "split_120vials_base.json") as f:
        s120 = json.load(f)

    evoob_vials = set(
        df[(df['oil_code'] == 'EVOOB') & (df['conc_pct'] == 0)]['vial_id'].unique()
    )
    camp_vials = set(df[df['conc_pct'] > 0]['vial_id'].unique())

    print()
    print("TABEL 2 -- split_120vials_base.json  (= split_deteksi_biner.json)")
    print(f"  {'partisi':<8}  {'EVOOB_murni':>14}  {'campuran':>10}  {'total':>7}")
    print(f"  {'-'*8}  {'-'*14}  {'-'*10}  {'-'*7}")

    for partisi in ['train', 'test']:
        p_vials = {v for v, s in s120.items() if s == partisi}
        n_ev    = len(p_vials & evoob_vials)
        n_ca    = len(p_vials & camp_vials)
        print(f"  {partisi:<8}  {n_ev:>14}  {n_ca:>10}  {len(p_vials):>7}")

    train_vials = {v for v, s in s120.items() if s == 'train'}
    n_lb0  = len(train_vials & evoob_vials)
    n_lb1  = len(train_vials & camp_vials)
    ratio  = n_lb1 / n_lb0 if n_lb0 > 0 else float('inf')
    print()
    print(f"  Rasio imbalance training:")
    print(f"    label_binary=0 (EVOOB)    : {n_lb0} vial")
    print(f"    label_binary=1 (campuran) : {n_lb1} vial")
    print(f"    Rasio 1 : {ratio:.1f}")


# ── BLOK UTAMA ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "D:/evoo_sers_pipeline")
    import config

    print("=" * 55)
    print("STAGE 3 -- MANAJEMEN SPLIT DATA")
    print("=" * 55)
    print("Konvensi nama file:")
    print("split_task3a.json = split_minyak_murni.json")
    print("split_120vials_base.json = split_deteksi_biner.json")
    print("=" * 55)
    print("")

    create_split_task3a(
        config.METADATA_PATH,
        config.SPLITS_DIR / "split_task3a.json"
    )

    print("")
    create_split_120vials_base(
        config.METADATA_PATH,
        config.SPLITS_DIR / "split_120vials_base.json"
    )

    print("")
    verify_splits(
        config.SPLITS_DIR,
        config.METADATA_PATH
    )

    print("")
    print_split_summary(
        config.SPLITS_DIR,
        config.METADATA_PATH
    )
