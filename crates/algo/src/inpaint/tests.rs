use super::*;

/// The mean is matched first: on a nearly flat bright patch with a noisy deviation ratio the
/// gain stays where the bias can still reach the target's mean.
#[test]
fn fit_matches_the_mean_before_the_contrast() {
    let a = Adapt { gain: (0.9, 1.1), bias: 0.04 };
    // Target mean 0.70, source mean 0.70; deviations 0.01 vs 0.004 (ratio 2.5).
    let n = 25.0;
    let (mt, ms, sdt, sds) = (0.70f32, 0.70f32, 0.01f32, 0.004f32);
    let (g, b) = fit(a, n, mt * n, (sdt * sdt + mt * mt) * n, ms * n, (sds * sds + ms * ms) * n);
    assert!((g * ms + b - mt).abs() < 1e-5, "mean {} vs {mt} (g {g}, b {b})", g * ms + b);
    // Where the mean can't be reached anyway, the limits hold as before.
    let (g, b) = fit(a, n, 0.2 * n, 0.04 * n, 0.9 * n, 0.81 * n);
    assert!((a.gain.0..=a.gain.1).contains(&g) && b.abs() <= a.bias + 1e-6);
}

/// A zero-width image has no pixels however tall it is claimed to be: no per-row table.
#[test]
fn zero_width_images_complete_without_sizing_by_height() {
    let p = CompleteParams::default();
    assert_eq!(complete(0, 1 << 40, 3, &[], &[], &p), Some(Vec::new()));
    assert_eq!(complete(1 << 40, 0, 3, &[], &[], &p), Some(Vec::new()));
}

/// Dimensions whose product wraps must be refused, not matched against tiny buffers.
#[test]
#[should_panic]
fn wrapping_dimension_products_are_refused() {
    let _ = complete(1 << 40, 1 << 40, 1, &[], &[], &CompleteParams::default());
}

/// A block size beyond `i32` falls back to the membrane fill instead of looping on a zero step.
#[test]
fn a_huge_synthesis_block_does_not_hang() {
    let (w, h) = (8, 8);
    let img = vec![0.5f32; w * h];
    let mut hole = vec![false; w * h];
    hole[27] = true;
    let out = synthesize(w, h, 1, &img, &hole, usize::MAX, 1);
    assert_eq!(out.len(), w * h);
}

/// Smooth gradient plus deterministic fine noise.
fn texture(w: usize, h: usize) -> Vec<f32> {
    let mut rng = Rng::new(7);
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let n = (rng.next() % 1000) as f32 / 1000.0 * 0.04 - 0.02;
            [0.3 + 0.004 * x + n, 0.5 + 0.002 * y + n, 0.4 + n]
        })
        .collect()
}

fn disc(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<bool> {
    (0..w * h).map(|i| ((i % w) as f32 - cx).hypot((i / w) as f32 - cy) < r).collect()
}

fn hole_rmse(a: &[f32], b: &[f32], hole: &[bool], ch: usize) -> f32 {
    let (mut e, mut n) = (0.0f32, 0);
    for (i, hh) in hole.iter().enumerate() {
        if *hh {
            for c in 0..ch {
                e += (a[i * ch + c] - b[i * ch + c]).powi(2);
                n += 1;
            }
        }
    }
    (e / n as f32).sqrt()
}

#[test]
fn completion_fills_blemish_from_texture() {
    let (w, h, ch) = (96, 96, 3);
    let clean = texture(w, h);
    let hole = disc(w, h, 48.0, 48.0, 9.0);
    let mut dirty = clean.clone();
    for (i, hh) in hole.iter().enumerate() {
        if *hh {
            dirty[i * ch..i * ch + ch].copy_from_slice(&[0.02, 0.02, 0.02]);
        }
    }
    let out = complete(w, h, ch, &dirty, &hole, &CompleteParams::default()).unwrap();
    let before = hole_rmse(&dirty, &clean, &hole, ch);
    let after = hole_rmse(&out, &clean, &hole, ch);
    assert!(after < 0.06 && after < before * 0.15, "rmse before {before} after {after}");
    // Outside the hole untouched.
    assert!(out.iter().zip(&dirty).zip(hole.iter().flat_map(|h| [*h; 3])).all(|((a, b), h)| h || a == b));
    // Deterministic.
    assert_eq!(out, complete(w, h, ch, &dirty, &hole, &CompleteParams::default()).unwrap());
}

#[test]
fn completion_continues_structure() {
    // Vertical stripes: the filled hole should keep the stripes (not a blur).
    let (w, h, ch) = (80, 80, 1);
    let clean: Vec<f32> = (0..w * h).map(|i| if (i % w / 4) % 2 == 0 { 0.2 } else { 0.8 }).collect();
    let hole = disc(w, h, 40.0, 40.0, 7.0);
    let dirty: Vec<f32> = clean.iter().zip(&hole).map(|(c, h)| if *h { 0.5 } else { *c }).collect();
    let out = complete(w, h, ch, &dirty, &hole, &CompleteParams::default()).unwrap();
    let err = hole_rmse(&out, &clean, &hole, ch);
    assert!(err < 0.15, "{err}");
}

#[test]
fn proximity_finds_matching_offset() {
    let (w, h, ch) = (80, 60, 1);
    // Periodic pattern with period 10 in x: a match is any multiple-of-10 displacement.
    let img: Vec<f32> = (0..w * h).map(|i| ((i % w) as f32 * std::f32::consts::TAU / 10.0).sin() * 0.4 + 0.5).collect();
    let hole = disc(w, h, 40.0, 30.0, 5.0);
    let (dx, dy) = best_offset(w, h, ch, &img, &hole, 3, 20).unwrap();
    assert_eq!(dx.rem_euclid(10), 0, "dx {dx} dy {dy}");
    assert!((dx, dy) != (0, 0));
}

#[test]
fn proximity_search_clamps_hostile_radii_without_overflow_or_hanging() {
    let (w, h, ch) = (24, 20, 1);
    let img: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 / w as f32).collect();
    let hole = disc(w, h, 12.0, 10.0, 2.0);
    // User-supplied values used to overflow i32 loops, cast a huge usize
    // ring into a negative number, or take billions of search iterations.
    let result = best_offset(w, h, ch, &img, &hole, usize::MAX, i32::MAX);
    if let Some((dx, dy)) = result {
        assert!(dx.abs() <= w as i32 && dy.abs() <= h as i32);
    }
    assert_eq!(best_offset(w, h, ch, &img, &hole, 2, -1), None);
    assert_eq!(best_offset(w, h, ch, &img, &hole, 2, 0), None);
}

/// Structure, fine noise and flat patches (so that some matches tie exactly), `ch` channels.
fn busy(w: usize, h: usize, ch: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let flat = (x / 9 + y / 7) % 5 == 0;
            let n = (rng.next() % 1000) as f32 / 1000.0;
            (0..ch).map(move |c| if flat { 0.25 + 0.1 * c as f32 } else { (0.2 + 0.004 * x as f32 + 0.1 * ((x + 2 * y + c) % 6) as f32 + 0.05 * n).min(1.0) })
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Roles: a hole, a band that is context only, a corner that is no image.
fn roles(w: usize, h: usize, hole: &[bool]) -> Vec<Px> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if hole[i] {
                Px::Hole
            } else if x < 4 && y < 6 {
                Px::Void
            } else if (w * 3 / 4..w * 3 / 4 + 3).contains(&x) {
                Px::Known
            } else {
                Px::Source
            }
        })
        .collect()
}

#[test]
fn a_hole_is_as_thick_as_it_is_through_not_along() {
    let (w, h) = (240, 120);
    let all = Bounds { x0: 0, y0: 0, x1: w, y1: h };
    let thickness = |hole: &[bool]| {
        let px: Vec<Px> = hole.iter().map(|&o| if o { Px::Hole } else { Px::Source }).collect();
        hole_thickness(w, hole_bounds(w, h, &px).unwrap_or(all), &px)
    };
    // A band 200 px long and 9 px thick; a disc of radius 20; the band touching the edge
    // counts the outside of the image as not hole.
    let band: Vec<bool> = (0..w * h).map(|i| (20..220).contains(&(i % w)) && (50..59).contains(&(i / w))).collect();
    assert!((9..=11).contains(&thickness(&band)), "{}", thickness(&band));
    assert!((39..=42).contains(&thickness(&disc(w, h, 120.0, 60.0, 20.0))));
    let edge: Vec<bool> = (0..w * h).map(|i| i / w < 9).collect();
    assert!((9..=11).contains(&thickness(&edge)), "{}", thickness(&edge));
}

/// A long thin hole goes the thin way (a shallow pyramid that starts from a membrane): it is
/// filled, only it changes, and the result does not depend on the thread count either.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn thin_holes_are_filled_the_same_on_any_number_of_threads() {
    let (w, h) = (150, 100);
    let img = busy(w, h, 3, 5);
    // A wavy line 6 px thick across the image.
    let hole: Vec<bool> = (0..w * h).map(|i| (((i % w) as f32 * 0.05).sin() * 15.0 + 50.0 - (i / w) as f32).abs() < 3.0).collect();
    let px = roles(w, h, &hole);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| complete_masked(w, h, 3, &img, &px, &CompleteParams::default(), &photocraft_raster::Interrupt::NONE)).unwrap().unwrap()
    };
    let one = run(1);
    assert_eq!(bits(&one), bits(&run(7)));
    assert!((0..w * h).all(|i| hole[i] || (0..3).all(|c| one[i * 3 + c].to_bits() == img[i * 3 + c].to_bits())));
    assert!((0..w * h).filter(|&i| hole[i]).all(|i| (0..3).all(|c| one[i * 3 + c].is_finite())));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn results_do_not_depend_on_the_thread_count() {
    // The coarsest canvas (68 x 61) still clears PAR_MIN. Keep the hole large enough for
    // wavefronts in the two finer levels with 16 threads, but not with 1 or 3 threads.
    let (w, h) = (272, 244);
    for (ch, adapt, few) in [(3, Adapt::NONE, false), (4, Adapt { gain: (0.9, 1.1), bias: 0.04 }, true)] {
        let img = busy(w, h, ch, 3);
        let hole = disc(w, h, 140.0, 130.0, 40.0);
        let px = roles(w, h, &hole);
        let p = CompleteParams { adapt, ..Default::default() };
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            bits(&pool.install(|| complete_masked(w, h, ch, &img, &px, &p, &photocraft_raster::Interrupt::NONE)).unwrap().unwrap())
        };
        let one = run(1);
        // Three threads split the same rows whether or not the patches are adapted.
        if few {
            assert_eq!(one, run(3), "{ch} channels, 3 threads");
        }
        assert_eq!(one, run(16), "{ch} channels, 16 threads");
    }
}

/// The onion peel as first written: every source in order, every known pixel summed.
fn onion_peel_plain(w: usize, h: usize, ch: usize, r: i32, img: &mut [f32], px: &[Px], sources: &[(i32, i32)]) {
    let mut known: Vec<bool> = px.iter().map(|k| matches!(k, Px::Known | Px::Source)).collect();
    loop {
        let front: Vec<usize> = (0..w * h)
            .filter(|&i| {
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                !known[i]
                    && px[i] == Px::Hole
                    && (-1..=1).any(|dy: i32| {
                        (-1..=1).any(|dx: i32| {
                            let (nx, ny) = (x + dx, y + dy);
                            nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h && known[ny as usize * w + nx as usize]
                        })
                    })
            })
            .collect();
        if front.is_empty() {
            break;
        }
        let vals: Vec<Vec<f32>> = front
            .iter()
            .map(|&i| {
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                let mut best = (f32::INFINITY, (0i32, 0i32));
                for &(sx, sy) in sources {
                    let (mut e, mut n) = (0.0f32, 0usize);
                    for dy in -r..=r {
                        for dx in -r..=r {
                            let (tx, ty) = (x + dx, y + dy);
                            if tx < 0 || ty < 0 || tx as usize >= w || ty as usize >= h || !known[ty as usize * w + tx as usize] {
                                continue;
                            }
                            let (ti, si) = ((ty as usize * w + tx as usize) * ch, ((sy + dy) as usize * w + (sx + dx) as usize) * ch);
                            for c in 0..ch {
                                let d = img[ti + c] - img[si + c];
                                e += d * d;
                            }
                            n += 1;
                        }
                    }
                    if n > 0 && e / (n as f32) < best.0 {
                        best = (e / n as f32, (sx, sy));
                    }
                }
                let si = (best.1.1 as usize * w + best.1.0 as usize) * ch;
                img[si..si + ch].to_vec()
            })
            .collect();
        for (&i, v) in front.iter().zip(vals) {
            img[i * ch..(i + 1) * ch].copy_from_slice(&v);
            known[i] = true;
        }
    }
}

/// #2805's case (upstream's own speed-up of the onion peel, superseded here): repeating
/// texture with many exact ties, two holes; the result must be the plain scan's to the bit.
#[test]
fn onion_peel_picks_exactly_what_the_plain_scan_picks() {
    let (w, h, ch, r) = (48, 40, 3, 3);
    let mut img = texture(w, h);
    for y in 0..h {
        for x in 6..w / 2 {
            for c in 0..ch {
                img[(y * w + x) * ch + c] = img[(y * w + x % 6) * ch + c];
            }
        }
    }
    let none = photocraft_raster::Interrupt::NONE;
    for hole in [disc(w, h, 20.0, 18.0, 7.5), disc(w, h, 34.0, 22.0, 5.0)] {
        let px: Vec<Px> = hole.iter().map(|h| if *h { Px::Hole } else { Px::Source }).collect();
        let near = integral(w, h, &hole);
        let sources: Vec<(i32, i32)> = (r..h as i32 - r)
            .flat_map(|y| (r..w as i32 - r).map(move |x| (x, y)))
            .filter(|&(x, y)| window_count(&near, w, h, x - r, y - r, x + r + 1, y + r + 1) == 0)
            .collect();
        let (mut fast, mut plain) = (img.clone(), img.clone());
        onion_peel(w, h, ch, r, &mut fast, &px, hole_bounds(w, h, &px).unwrap(), &sources, &none).unwrap();
        onion_peel_plain(w, h, ch, r, &mut plain, &px, &sources);
        assert!(fast.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_ne!(fast, img);
    }
}

#[test]
fn onion_peel_takes_the_plain_scans_sources() {
    let none = photocraft_raster::Interrupt::NONE;
    for (w, h, ch, seed) in [(44, 36, 1, 1), (50, 40, 3, 2), (40, 40, 4, 3)] {
        let mut img = busy(w, h, ch, seed);
        // Also an image of a few exact values, where many sources tie.
        if seed == 3 {
            img.iter_mut().for_each(|v| *v = (*v * 3.0).round() / 3.0);
        }
        let hole = disc(w, h, w as f32 * 0.45, h as f32 * 0.5, 7.5);
        let px = roles(w, h, &hole);
        let valid = valid_sources(w, h, 3, &px, &none).unwrap();
        let sources = Sources::new(&valid, w).all(&valid, w);
        let (mut a, mut b) = (img.clone(), img.clone());
        onion_peel(w, h, ch, 3, &mut a, &px, hole_bounds(w, h, &px).unwrap(), &sources, &none).unwrap();
        onion_peel_plain(w, h, ch, 3, &mut b, &px, &sources);
        assert_eq!(bits(&a), bits(&b), "{w}×{h}×{ch}");
    }
}

#[test]
fn least_sum_is_where_the_quotient_crosses() {
    let mut rng = Rng::new(5);
    for i in 0..4000 {
        let n = (1 + rng.next() % 49) as f32;
        let v = match i % 4 {
            0 => 0.0,
            1 => (rng.next() % 1000) as f32 * 1e-9,
            _ => (rng.next() % 1_000_000) as f32 / 1_000_000.0,
        };
        for strict in [true, false] {
            let holds = |e: f32| if strict { e / n > v } else { e / n >= v };
            let e = least_sum(v, n, strict);
            assert!(holds(e), "{v} {n} {strict}: {e}");
            assert!(e == 0.0 || !holds(e.next_down()), "{v} {n} {strict}: {e} is not the least");
        }
    }
    assert_eq!(least_sum(f32::INFINITY, 4.0, true), f32::INFINITY);
}

#[test]
fn valid_sources_are_the_wholly_copyable_patches() {
    let (w, h, r) = (37, 29, 2);
    let mut rng = Rng::new(9);
    let px: Vec<Px> = (0..w * h)
        .map(|_| match rng.next() % 23 {
            0 => Px::Hole,
            1 => Px::Void,
            2 => Px::Known,
            _ => Px::Source,
        })
        .collect();
    let valid = valid_sources(w, h, r, &px, &photocraft_raster::Interrupt::NONE).unwrap();
    let source: Vec<bool> = px.iter().map(|k| *k == Px::Source).collect();
    let ss = integral(w, h, &source);
    let (ri, full) = (r as i32, ((2 * r + 1) * (2 * r + 1)) as u32);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let inside = x >= ri && y >= ri && x + ri < w as i32 && y + ri < h as i32;
            let want = inside && window_count(&ss, w, h, x - ri, y - ri, x + ri + 1, y + ri + 1) == full;
            assert_eq!(valid[y as usize * w + x as usize], want, "({x}, {y})");
        }
    }
    // Counting per row and block finds the centres in order.
    let sources = Sources::new(&valid, w);
    let list = sources.all(&valid, w);
    assert!(list.len() > 10 && list.len() == sources.len());
    for (k, p) in list.iter().enumerate() {
        assert_eq!(sources.nth(k, &valid, w), *p);
    }
    // And on a grid wider than a block, with empty blocks and rows.
    let (w, h) = (300, 9);
    let wide: Vec<bool> = (0..w * h).map(|i| (i % w) % 7 == 3 && (i % w) / 64 != 2 && i / w != 4).collect();
    let sources = Sources::new(&wide, w);
    let list = sources.all(&wide, w);
    for (k, p) in list.iter().enumerate() {
        assert_eq!(sources.nth(k, &wide, w), *p);
    }
}

#[test]
fn full_patches_measure_as_clipped_ones() {
    let (w, h, ch, r) = (46, 38, 4, 3);
    let mut img = busy(w, h, ch, 4);
    let hole = disc(w, h, 20.0, 18.0, 6.0);
    let px = roles(w, h, &hole);
    let none = photocraft_raster::Interrupt::NONE;
    let hb = hole_bounds(w, h, &px).unwrap();
    let tb = hb.grow(r, w, h);
    let valid = valid_sources(w, h, r, &px, &none).unwrap();
    let picks: Vec<(i32, i32)> = Sources::new(&valid, w).all(&valid, w).iter().step_by(37).copied().collect();
    assert!(picks.len() > 5);
    for adapt in [Adapt::NONE, Adapt { gain: (0.8, 1.25), bias: 0.08 }] {
        for keep in [false, true] {
            let cells = Cells::around(w, r, &px, hb, tb);
            let mut s = Solver {
                w,
                h,
                ch,
                r: r as i32,
                img: &mut img,
                guide: None,
                mimg: None,
                coherence: 0.0,
                stamp: false,
                blend_edge: false,
                reach: 0,
                depth: None,
                uses: None,
                px: &px,
                valid: valid.clone(),
                cells,
                full: Vec::new(),
                tmom: Vec::new(),
                smom: Vec::new(),
                adapt,
                unadapted_channel: None,
                ctl: none,
            };
            s.prepare(keep);
            let nnf = vec![picks[0]; s.cells.len()];
            let mut cost = vec![f32::INFINITY; s.cells.len()];
            s.costs(&nnf, &mut cost).unwrap();
            let mut checked = 0;
            let cells: Vec<(usize, usize, usize)> = s.cells.iter().collect();
            for (k, x, y) in cells {
                if !s.full[k] {
                    continue;
                }
                let t = (x as i32, y as i32);
                for &src in &picks {
                    if adapt.is_none() {
                        let exact = s.dist_clipped(t, src, f32::INFINITY);
                        assert_eq!(s.dist_full(t, src, f32::INFINITY).to_bits(), exact.to_bits());
                        for cutoff in [exact * 0.5, exact, exact * 2.0] {
                            let (a, b) = (s.dist_full(t, src, cutoff), s.dist_clipped(t, src, cutoff));
                            assert_eq!(a < cutoff, b < cutoff);
                        }
                    } else {
                        let (mut m1, mut m2) = ([[0.0f32; 5]; 4], [[0.0f32; 5]; 4]);
                        s.moments_full(k, t, src, &mut m1);
                        assert_eq!(s.moments(t, src, &mut m2), (2 * r + 1) * (2 * r + 1));
                        assert_eq!(m1.map(|c| c.map(f32::to_bits)), m2.map(|c| c.map(f32::to_bits)));
                        assert_eq!(s.dist_adapted_full(k, t, src).to_bits(), s.dist_adapted(t, src).to_bits());
                    }
                    checked += 1;
                }
            }
            assert!(checked > 100, "{checked}");
        }
    }
}

#[test]
fn owned_completion_fills_in_place_or_gives_the_pixels_back() {
    let (w, h, ch) = (64, 52, 3);
    let img = busy(w, h, ch, 6);
    let hole = disc(w, h, 30.0, 26.0, 8.0);
    let px = roles(w, h, &hole);
    let (p, none) = (CompleteParams::default(), photocraft_raster::Interrupt::NONE);
    let borrowed = complete_masked(w, h, ch, &img, &px, &p, &none).unwrap().unwrap();
    let owned = complete_masked_owned(w, h, ch, img.clone(), &px, &p, &none).unwrap().unwrap();
    assert_eq!(bits(&owned), bits(&borrowed));
    // Nothing may be copied: no completion, and the pixels come back as they were.
    let known: Vec<Px> = px.iter().map(|k| if *k == Px::Source { Px::Known } else { *k }).collect();
    assert!(complete_masked(w, h, ch, &img, &known, &p, &none).unwrap().is_none());
    let back = complete_masked_owned(w, h, ch, img.clone(), &known, &p, &none).unwrap().unwrap_err();
    assert_eq!(bits(&back), bits(&img));
    // Cancelled, it stops.
    let yes = || true;
    assert!(complete_masked_owned(w, h, ch, img, &px, &p, &photocraft_raster::Interrupt::cancel_only(&yes)).is_err());
}

#[test]
fn synthesis_fills_hole_with_plausible_values() {
    let (w, h, ch) = (64, 64, 3);
    let clean = texture(w, h);
    let hole = disc(w, h, 32.0, 32.0, 6.0);
    let out = synthesize(w, h, ch, &clean, &hole, 8, 3);
    let err = hole_rmse(&out, &clean, &hole, ch);
    assert!(err < 0.15, "{err}");
    assert!(out.iter().all(|v| v.is_finite()));
}

/// The target cells are the centres within the patch radius of a hole pixel, numbered in
/// raster order, however ragged the hole.
#[test]
fn target_cells_are_the_centres_near_the_hole() {
    let mut rng = Rng::new(5);
    for (w, h, r) in [(41usize, 33usize, 3usize), (17, 60, 1), (64, 9, 2), (5, 5, 3)] {
        let hole: Vec<bool> = (0..w * h).map(|i| (i % w + i / w).is_multiple_of(11) || rng.next().is_multiple_of(17)).collect();
        let px = roles(w, h, &hole);
        let hb = hole_bounds(w, h, &px).unwrap();
        let tb = hb.grow(r, w, h);
        let cells = Cells::around(w, r, &px, hb, tb);
        let mut k = 0;
        for y in 0..h {
            for x in 0..w {
                let near = (y.saturating_sub(r)..(y + r + 1).min(h)).any(|yy| (x.saturating_sub(r)..(x + r + 1).min(w)).any(|xx| hole[yy * w + xx]));
                assert_eq!(cells.index(x, y), near.then_some(k), "({x}, {y}) in {w}×{h}, r {r}");
                k += usize::from(near);
            }
        }
        assert_eq!(cells.len(), k);
        assert!(cells.iter().enumerate().all(|(i, (n, x, y))| i == n && cells.index(x, y) == Some(n)));
        for y in tb.y0..tb.y1 {
            for x in tb.x0..tb.x1 {
                let row: Vec<usize> = cells.iter().filter(|c| c.2 == y).map(|c| c.1).collect();
                assert_eq!(cells.in_row(y, x, true), row.iter().filter(|c| **c < x).count());
                assert_eq!(cells.in_row(y, x, false), row.iter().filter(|c| **c > x).count());
            }
            assert_eq!(cells.before_row(y + 1) - cells.before_row(y), cells.row(y).iter().map(|s| s.x1 - s.x0).sum::<usize>());
        }
    }
}

/// A fill area along all four borders (the selection of a panorama's empty edges) keeps its
/// per-target tables to the ring, not to its bounds (the whole image).
#[test]
fn a_border_ring_has_targets_only_along_the_borders() {
    let (w, h, r, band) = (400, 300, 3, 6);
    let hole: Vec<bool> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            x < band || y < band || x >= w - band || y >= h - band
        })
        .collect();
    let px = roles(w, h, &hole);
    let hb = hole_bounds(w, h, &px).unwrap();
    let cells = Cells::around(w, r, &px, hb, hb.grow(r, w, h));
    let ring = w * h - (w - 2 * (band + r)) * (h - 2 * (band + r));
    assert_eq!(cells.len(), ring);
    assert!(cells.len() * 5 < hb.area(), "{} targets of {}", cells.len(), hb.area());
    // And the ring fills from the image (deterministically, whatever the thread count).
    let img = busy(w, h, 3, 8);
    let p = CompleteParams { adapt: Adapt { gain: (0.8, 1.25), bias: 0.08 }, ..Default::default() };
    let a = complete(w, h, 3, &img, &hole, &p).expect("filled");
    let b = complete(w, h, 3, &img, &hole, &p).expect("filled");
    assert_eq!(bits(&a), bits(&b));
    assert!(a.iter().all(|v| v.is_finite()));
}

/// A guide decides the fill's layout: a hole across the line between a bright upper half and a
/// dark lower one, guided by the picture as it was, comes out with the line where it was, and
/// closer to the picture than the unguided fill. The pixels outside the hole stay as they are.
#[test]
fn a_guide_steers_the_fill_towards_it() {
    let (w, h, ch) = (120, 96, 3);
    let base = busy(w, h, ch, 6);
    let truth: Vec<f32> = base.iter().enumerate().map(|(i, v)| if i / ch / w < 40 { (v + 0.4).min(1.0) } else { v * 0.5 }).collect();
    let hole = disc(w, h, 60.0, 40.0, 22.0);
    let px = roles(w, h, &hole);
    let p = CompleteParams::default();
    let none = photocraft_raster::Interrupt::NONE;
    let plain = complete_masked_owned(w, h, ch, truth.clone(), &px, &p, &none).unwrap().unwrap();
    let guided = complete_guided_owned(w, h, ch, truth.clone(), &px, &truth, 1.0, &p, &none).unwrap().unwrap();
    // The layout, not the pixels: the fill stamps pieces of the texture, so compare 7 × 7 means.
    let soft = |v: &[f32]| -> Vec<f32> {
        (0..v.len())
            .map(|i| {
                let (x, y, c) = ((i / ch) % w, i / ch / w, i % ch);
                let (x0, x1, y0, y1) = (x.saturating_sub(3), (x + 4).min(w), y.saturating_sub(3), (y + 4).min(h));
                let n = ((x1 - x0) * (y1 - y0)) as f32;
                (y0..y1).flat_map(|yy| (x0..x1).map(move |xx| (yy * w + xx) * ch + c)).map(|j| v[j]).sum::<f32>() / n
            })
            .collect()
    };
    let st = soft(&truth);
    let (e_plain, e_guided) = (hole_rmse(&soft(&plain), &st, &hole, ch), hole_rmse(&soft(&guided), &st, &hole, ch));
    assert!(e_guided < e_plain, "guided {e_guided} vs unguided {e_plain}");
    // Bright above the line, dark below it, inside the hole too.
    let mean = |y: usize| (40..80).map(|x| guided[(y * w + x) * ch]).sum::<f32>() / 40.0;
    assert!(mean(30) > mean(50) + 0.2, "{} above vs {} below", mean(30), mean(50));
    for (i, hh) in hole.iter().enumerate() {
        if !*hh {
            assert_eq!(bits(&guided[i * ch..(i + 1) * ch]), bits(&truth[i * ch..(i + 1) * ch]));
        }
    }
}

/// A soft guide (a model's fill scaled up) still decides the layout: guided by the picture
/// blurred over 6 pixels and told so, the fill keeps the line between the bright and dark halves
/// and comes out sharp, as textured as the picture rather than as soft as the guide.
#[test]
fn a_soft_guide_gives_the_layout_and_the_picture_the_detail() {
    let (w, h, ch) = (120, 96, 3);
    let base = busy(w, h, ch, 6);
    let truth: Vec<f32> = base.iter().enumerate().map(|(i, v)| if i / ch / w < 40 { (v + 0.4).min(1.0) } else { v * 0.5 }).collect();
    // The guide: 6 × 6 block means, scaled back up.
    let mut soft = truth.clone();
    for by in (0..h).step_by(6) {
        for bx in (0..w).step_by(6) {
            for c in 0..ch {
                let cells: Vec<usize> = (by..(by + 6).min(h)).flat_map(|y| (bx..(bx + 6).min(w)).map(move |x| y * w + x)).collect();
                let mean = cells.iter().map(|i| truth[i * ch + c]).sum::<f32>() / cells.len() as f32;
                for i in cells {
                    soft[i * ch + c] = mean;
                }
            }
        }
    }
    let hole = disc(w, h, 60.0, 40.0, 22.0);
    let px = roles(w, h, &hole);
    let p = CompleteParams::default();
    let none = photocraft_raster::Interrupt::NONE;
    let guided = complete_guided_owned(w, h, ch, truth.clone(), &px, &soft, 6.0, &p, &none).unwrap().unwrap();
    let mean = |y: usize| (40..80).map(|x| guided[(y * w + x) * ch]).sum::<f32>() / 40.0;
    assert!(mean(30) > mean(50) + 0.2, "{} above vs {} below", mean(30), mean(50));
    // Detail: neighbouring pixels in the hole differ about as much as in the picture, far more
    // than in the guide.
    let roughness = |v: &[f32]| {
        let d: Vec<f32> = (0..w * h).filter(|&i| hole[i] && i % w + 1 < w && hole[i + 1]).map(|i| (v[i * ch] - v[(i + 1) * ch]).abs()).collect();
        d.iter().sum::<f32>() / d.len() as f32
    };
    let (r_fill, r_truth, r_guide) = (roughness(&guided), roughness(&truth), roughness(&soft));
    assert!(r_fill > 0.5 * r_truth && r_fill > 2.0 * r_guide, "fill {r_fill}, picture {r_truth}, guide {r_guide}");
}

/// A model's fill lighter and flatter than the picture around it takes the picture's tones; the
/// picture itself is left alone.
#[test]
fn a_guide_lighter_than_the_picture_takes_its_tones() {
    let (w, h, ch) = (96usize, 64usize, 3usize);
    let hole: Vec<bool> = (0..w * h).map(|i| (32..64).contains(&(i % w))).collect();
    // Rows alternate dark and light around the hole (mean 0.3); the guide in it is light and flat.
    let mut g: Vec<f32> = (0..w * h)
        .flat_map(|i| {
            let odd = ((i / w) % 2) as f32;
            let v = if hole[i] { 0.6 + 0.02 * odd } else { 0.2 + 0.2 * odd };
            [v, v, v]
        })
        .collect();
    let before = g.clone();
    match_guide_tones(w, h, ch, 3, &mut g, &hole, 16);
    let hole_mean = (0..w * h).filter(|&i| hole[i]).map(|i| g[i * ch]).sum::<f32>() / (0..w * h).filter(|&i| hole[i]).count() as f32;
    assert!((hole_mean - 0.3).abs() < 0.03, "the hole's mean {hole_mean}");
    assert!(g.iter().zip(&before).enumerate().all(|(k, (a, b))| hole[k / ch] || a == b), "the picture is untouched");
}

/// Nearby: every match a search step gives is within reach of its target, also from a start
/// out of reach (a random one, a coarser level's) and with the whole picture searched.
#[test]
fn a_nearby_fill_takes_matches_only_within_reach() {
    let (w, h, ch, r) = (90, 60, 3, 3);
    let mut img = busy(w, h, ch, 4);
    let hole = disc(w, h, 45.0, 30.0, 8.0);
    let px: Vec<Px> = hole.iter().map(|hh| if *hh { Px::Hole } else { Px::Source }).collect();
    let none = photocraft_raster::Interrupt::NONE;
    let hb = hole_bounds(w, h, &px).unwrap();
    let valid = valid_sources(w, h, r, &px, &none).unwrap();
    let far = Sources::new(&valid, w).all(&valid, w).into_iter().max_by_key(|p| (p.0 - 45).abs() + (p.1 - 30).abs()).unwrap();
    let reach = 12;
    let mut s = Solver {
        w,
        h,
        ch,
        r: r as i32,
        img: &mut img,
        guide: None,
        mimg: None,
        coherence: 0.0,
        stamp: false,
        blend_edge: false,
        reach,
        depth: Some(solver::Depth::new(&valid, w, h, reach as usize, reach, 0.0, &[])),
        uses: None,
        px: &px,
        valid: valid.clone(),
        cells: Cells::around(w, r, &px, hb, hb.grow(r, w, h)),
        full: Vec::new(),
        tmom: Vec::new(),
        smom: Vec::new(),
        adapt: Adapt::NONE,
        unadapted_channel: None,
        ctl: none,
    };
    s.prepare(false);
    assert!(!s.allowed((45, 30), far) && s.allowed((45, 30), (45 + reach, 30 - reach)));
    let mut rng = Rng::new(9);
    let cells: Vec<(usize, usize, usize)> = s.cells.iter().collect();
    for (k, x, y) in cells {
        let t = (x as i32, y as i32);
        let (m, c) = s.pm_step(t, k, (far, 0.0), Some(far), Some(far), 1, &mut rng, w as i32);
        assert!(s.allowed(t, m), "{t:?} took {m:?}");
        assert!(c.is_finite());
    }
}

/// Same depth: a target copies from about its own rows, more the farther it is from the
/// horizon; one with no source within reach in its rows, as far again as the nearest rows that
/// have one, twice over; and each block has a source to fall back on.
#[test]
fn a_same_depth_fill_copies_from_about_its_own_rows() {
    let (w, h, reach) = (64, 64, 8);
    // Sources only in the top 16 rows.
    let valid: Vec<bool> = (0..w * h).map(|i| i / w < 16).collect();
    let d = solver::Depth::new(&valid, w, h, reach, 2, 0.0, &[]);
    assert_eq!(d.rows((30, 8)), 2, "a row with sources");
    // Row 40 is in block row 5 (of 8 rows each); the nearest with sources is block row 1.
    assert_eq!(d.rows((30, 40)), 2 + 2 * 32);
    // From a horizon at row 40: half the distance to it.
    let d = solver::Depth::new(&valid, w, h, reach, 2, 0.5, &[40.0; 64]);
    assert_eq!((d.rows((30, 10)), d.rows((30, 40))), (15, 2 + 2 * 32));
    // Sources across the picture's top, and down its left 40 columns: block column 7 (columns
    // 56..64) has none within 8 columns of all its pixels but in the top block row, 5 block rows
    // up; block column 5 (40..48) has column 39.
    let valid: Vec<bool> = (0..w * h).map(|i| i % w < 40 || i / w < 8).collect();
    let d = solver::Depth::new(&valid, w, h, reach, 2, 0.0, &[]);
    assert_eq!(d.rows((44, 40)), 2, "valid columns within reach");
    assert_eq!(d.rows((60, 40)), 2 + 2 * 40);
    for t in [(44, 40), (60, 40), (63, 63)] {
        let s = d.fallback(t).unwrap();
        assert!(valid[s.1 as usize * w + s.0 as usize] && (s.0 - t.0).abs() <= reach as i32 && (s.1 - t.1).abs() <= d.rows(t) + 8, "{t:?}: {s:?}");
    }
}

/// Near the horizon: the ground just below it may copy from more rows (from only a few it made
/// streaks like roads), and away from it neither side copies the horizon's own line.
#[test]
fn the_horizons_line_stays_on_the_horizon() {
    let (w, h, reach, least) = (64, 64, 16, 2);
    let valid = vec![true; w * h];
    let d = solver::Depth::new(&valid, w, h, reach, least, 0.0, &[30.0; 64]);
    assert!(d.rows((10, 32)) > d.rows((10, 28)), "more rows just below the horizon than just above it");
    // The band is 4 rows each way of row 30.
    assert!(!d.off_band((10, 50), (20, 31)), "deep in the ground, not the horizon's line");
    assert!(!d.off_band((10, 10), (20, 29)), "high in the sky, not the horizon's line");
    assert!(!d.off_band((10, 50), (20, 10)), "nor the other side");
    assert!(d.off_band((10, 50), (20, 45)), "the ground copies ground");
    assert!(d.off_band((10, 31), (20, 30)), "and along the horizon, its line");
    // Without a horizon, no band.
    let d = solver::Depth::new(&valid, w, h, reach, least, 0.0, &[]);
    assert!(d.off_band((10, 50), (20, 1)));
}

/// Along a tilted horizon, the same depth is the same distance from it, not the same row: a
/// source 10 columns on, where the horizon is 5 rows lower, matches a target 5 rows higher.
#[test]
fn the_same_depth_follows_a_tilted_horizon() {
    let (w, h, ch, r) = (80, 60, 3, 3);
    let mut img = busy(w, h, ch, 2);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w >= 64 { Px::Hole } else { Px::Source }).collect();
    let none = photocraft_raster::Interrupt::NONE;
    let hb = hole_bounds(w, h, &px).unwrap();
    let valid = valid_sources(w, h, r, &px, &none).unwrap();
    // The horizon sinks half a row per column.
    let horizon: Vec<f32> = (0..w).map(|x| 20.0 + x as f32 / 2.0).collect();
    let mut s = Solver {
        w,
        h,
        ch,
        r: r as i32,
        img: &mut img,
        guide: None,
        mimg: None,
        coherence: 0.0,
        stamp: false,
        blend_edge: false,
        reach: 40,
        depth: Some(solver::Depth::new(&valid, w, h, 40, 1, 0.0, &horizon)),
        uses: None,
        px: &px,
        valid: valid.clone(),
        cells: Cells::around(w, r, &px, hb, hb.grow(r, w, h)),
        full: Vec::new(),
        tmom: Vec::new(),
        smom: Vec::new(),
        adapt: Adapt::NONE,
        unadapted_channel: None,
        ctl: none,
    };
    s.prepare(false);
    assert!(s.allowed((70, 30), (60, 25)), "10 columns back, the horizon is 5 rows higher");
    assert!(!s.allowed((70, 30), (60, 30)), "the same row is 5 rows deeper there");
}

/// A grey picture: smooth sky above row `at(x)`, busy ground below (no colour to go by).
fn landscape(w: usize, h: usize, at: impl Fn(usize) -> f32) -> Vec<f32> {
    let mut seed = 7u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    (0..w * h).map(|i| if ((i / w) as f32) < at(i % w) { 0.62 + 0.01 * noise() } else { 0.35 + 0.25 * noise() }).collect()
}

/// The horizon is where the smooth sky meets the busy ground, found without colour; carried
/// into a hole over the right of the picture on its own slope.
#[test]
fn the_horizon_is_found_by_its_edge_and_carried_on_its_slope() {
    let (w, h) = (400, 200);
    let at = |x: usize| 80.0 + x as f32 * 0.05;
    let img = landscape(w, h, at);
    let line = find_horizon(&img, &vec![false; w * h], w, h, 1, 1, None).expect("a horizon");
    for x in [10, 200, 390] {
        assert!((line[x] - at(x)).abs() <= 2.5, "column {x}: {} not {}", line[x], at(x));
    }
    let hole: Vec<bool> = (0..w * h).map(|i| i % w >= 300).collect();
    let line = find_horizon(&img, &hole, w, h, 1, 1, None).expect("a horizon");
    assert!((line[395] - at(395)).abs() <= 4.0, "carried on: {} not {}", line[395], at(395));
}

/// A picture with no line across it has no horizon.
#[test]
fn a_picture_without_a_line_across_has_no_horizon() {
    let (w, h) = (300, 200);
    let img = landscape(w, h, |_| -1.0);
    assert_eq!(find_horizon(&img, &vec![false; w * h], w, h, 1, 1, None), None);
}

/// Two lines across (a bank of cloud's flat base and the horizon): a line the user drew picks
/// which, and the horizon follows the picture's edge near it rather than the line as drawn.
#[test]
fn a_drawn_line_picks_the_horizon_and_the_edge_near_it_is_followed() {
    let (w, h) = (400, 240);
    let mut img = landscape(w, h, |_| 150.0);
    // A bright, smooth bank down to row 60.
    for v in img.iter_mut().take(60 * w) {
        *v = 0.95;
    }
    let hint = |y: f32| Some(Hint { from: [0.0, y], to: [400.0, y + 4.0] });
    let low = find_horizon(&img, &vec![false; w * h], w, h, 1, 1, hint(146.0)).unwrap();
    assert!((low[200] - 150.0).abs() <= 2.5, "{}", low[200]);
    let high = find_horizon(&img, &vec![false; w * h], w, h, 1, 1, hint(56.0)).unwrap();
    assert!((high[200] - 60.0).abs() <= 2.5, "{}", high[200]);
}

/// Seamless levels: a fill lighter than the picture beside it is brought down to it, all the
/// way across a strip along the picture's edge; a step too large to be a level (a cloud by sky)
/// is left as it is.
#[test]
fn a_fill_takes_the_levels_of_the_picture_beside_it() {
    let (w, h, ch) = (160, 64, 3);
    let hole: Vec<bool> = (0..w * h).map(|i| i % w >= 96).collect();
    let mut img: Vec<f32> = (0..w * h).flat_map(|i| if i % w >= 96 { [0.43; 3] } else { [0.4; 3] }).collect();
    seamless_levels(&mut img, &hole, w, h, ch, 3);
    for x in [100, 150] {
        let v = img[(32 * w + x) * ch];
        assert!((v - 0.4).abs() < 0.004, "column {x}: {v}");
    }
    assert_eq!(img[(32 * w + 20) * ch], 0.4, "the picture is kept");
    let mut big: Vec<f32> = (0..w * h).flat_map(|i| if i % w >= 96 { [0.7; 3] } else { [0.4; 3] }).collect();
    seamless_levels(&mut big, &hole, w, h, ch, 3);
    assert_eq!(big[(32 * w + 120) * ch], 0.7);
}

/// Seamless levels measures the step right at the edge: a fill that already meets the picture
/// there but is lighter further in is left as it is at the edge, not lowered below the picture
/// (a dark line along a panorama's edge).
#[test]
fn a_fill_that_meets_the_picture_at_its_edge_is_not_lowered_there() {
    let (w, h, ch) = (160, 64, 3);
    let hole: Vec<bool> = (0..w * h).map(|i| i % w >= 96).collect();
    // The picture and the fill's first 4 px at 0.4, the fill further in at 0.46.
    let mut img: Vec<f32> = (0..w * h).flat_map(|i| if i % w < 100 { [0.4; 3] } else { [0.46; 3] }).collect();
    seamless_levels(&mut img, &hole, w, h, ch, 3);
    for x in 96..100 {
        let v = img[(32 * w + x) * ch];
        assert!((v - 0.4).abs() < 0.004, "column {x}: {v}");
    }
}

/// Open sky in the fill is painted from the picture's clear sky: a blotchy pieced sky (blocks a little lighter and
/// darker each) comes out smooth, in the tone of the picture's sky at each height.
#[test]
fn a_blotchy_filled_sky_is_painted_smooth_in_the_pictures_tone() {
    let (w, h, edge) = (320usize, 240usize, 160usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let noise = |i: usize| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / (1u64 << 24) as f32 * 0.02 - 0.01;
    let sky = |y: usize| [0.3 + 0.1 * y as f32 / h as f32, 0.4, 0.6];
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = if x < edge {
                // Pieced: each 16 px block off by up to 0.08.
                let off = (((x / 16) * 7 + (y / 16) * 13) % 9) as f32 / 8.0 * 0.16 - 0.08;
                sky(y).map(|c| c + off)
            } else if x >= 280 && y < 100 {
                [0.85, 0.85, 0.86]
            } else {
                sky(y).map(|c| c + noise(i))
            };
            img[i * 3..i * 3 + 3].copy_from_slice(&v);
        }
    }
    let painted = super::sky_paint::paint(&mut img, &px, (w, h, 3), |_| 200, 1);
    assert!(painted > 0, "nothing painted");
    let (mut worst, mut at) = (0.0f32, (0, 0));
    for by in (40..150).step_by(16) {
        for bx in (16..144).step_by(16) {
            let mean = (by..by + 16).flat_map(|y| (bx..bx + 16).map(move |x| (y, x))).map(|(y, x)| img[(y * w + x) * 3]).sum::<f32>() / 256.0;
            let off = (mean - sky(by + 8)[0]).abs();
            if off > worst {
                (worst, at) = (off, (bx, by));
            }
        }
    }
    assert!(worst < 0.02, "a block of the painted sky is {worst} off the picture's sky at {at:?}");
}

/// Where the hole meets an even haze of the picture's (lighter and greyer than its clear sky, so the split counts it as
/// cloud), the painted sky meets the haze instead of stepping down to the clear sky's tone beside it.
#[test]
fn the_painted_sky_meets_an_even_haze_at_the_holes_edge() {
    let (w, h, edge) = (520usize, 240usize, 160usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let noise = |i: usize| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / (1u64 << 24) as f32 * 0.02 - 0.01;
    let sky = |y: usize| [0.3 + 0.1 * y as f32 / h as f32, 0.4, 0.6];
    // The haze ends well away from the hole: where it meets the clear sky inside a block, that block has shapes, and
    // near a cloud's shapes neither the pieced fill gives way nor is the picture met as it looks.
    let haze = [0.62, 0.62, 0.66];
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = if x < edge {
                sky(y)
            } else if x >= 480 && y < 60 {
                // A cloud with shapes: 8 px squares lighter and darker.
                let lum = if (x / 8 + y / 8).is_multiple_of(2) { 0.95 } else { 0.78 };
                [lum, lum, lum + 0.01]
            } else if x < 344 && y < 160 {
                haze.map(|c| c + noise(i))
            } else {
                sky(y).map(|c| c + noise(i))
            };
            img[i * 3..i * 3 + 3].copy_from_slice(&v);
        }
    }
    super::sky_paint::paint(&mut img, &px, (w, h, 3), |_| 200, 1);
    let near = (16..96).flat_map(|y| (144..edge).map(move |x| (y, x))).map(|(y, x)| img[(y * w + x) * 3]).sum::<f32>() / (80 * 16) as f32;
    assert!((near - haze[0]).abs() < 0.05, "the fill beside the haze is {near}, the haze {}", haze[0]);
}

/// Where the picture beside the hole is an even mix of clear sky and lighter haze (pixel by pixel), its clear pixels are
/// only its darker ones: the painted sky meets the mix as it looks, not its clear pixels' darker mean.
#[test]
fn the_painted_sky_meets_an_even_mix_of_sky_and_haze_as_it_looks() {
    let (w, h, edge) = (520usize, 240usize, 160usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let sky = |y: usize| [0.3 + 0.1 * y as f32 / h as f32, 0.4, 0.6];
    let haze = [0.62, 0.62, 0.66];
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = if x >= 480 && y < 60 {
                let lum = if (x / 8 + y / 8).is_multiple_of(2) { 0.95 } else { 0.78 };
                [lum, lum, lum + 0.01]
            } else if x >= edge && x < 344 && y < 160 && (x + y).is_multiple_of(2) {
                haze
            } else {
                sky(y)
            };
            img[i * 3..i * 3 + 3].copy_from_slice(&v);
        }
    }
    let looks = (0..80).map(|y| (img[(y * w + edge) * 3] + img[(y * w + edge + 1) * 3]) / 2.0).sum::<f32>() / 80.0;
    super::sky_paint::paint(&mut img, &px, (w, h, 3), |_| 200, 1);
    let near = (16..96).flat_map(|y| (144..edge).map(move |x| (y, x))).map(|(y, x)| img[(y * w + x) * 3]).sum::<f32>() / (80 * 16) as f32;
    assert!((near - looks).abs() < 0.05, "the fill beside the mix is {near}, the mix looks {looks}");
}

/// A haze with faint blobs (cloudier than the clear sky, but without a cloud's shapes) beside the hole is painted over
/// in its own tone, not left as the pieced fill as if it were a cloud's edge.
#[test]
fn a_haze_with_faint_blobs_beside_the_hole_is_painted_in_its_tone() {
    let (w, h, edge) = (520usize, 240usize, 160usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let sky = |y: usize| [0.3 + 0.1 * y as f32 / h as f32, 0.4, 0.6];
    let blob = |x: usize, y: usize| 0.02 * ((x as f32 / 10.0).sin() * (y as f32 / 10.0).cos());
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = if x >= 480 && y < 60 {
                let lum = if (x / 8 + y / 8).is_multiple_of(2) { 0.95 } else { 0.78 };
                [lum, lum, lum + 0.01]
            } else if x >= edge && x < 344 && y < 160 {
                [0.62, 0.62, 0.66].map(|c| c + blob(x, y))
            } else {
                sky(y)
            };
            img[i * 3..i * 3 + 3].copy_from_slice(&v);
        }
    }
    super::sky_paint::paint(&mut img, &px, (w, h, 3), |_| 200, 1);
    let near = (16..96).flat_map(|y| (144..edge).map(move |x| (y, x))).map(|(y, x)| img[(y * w + x) * 3]).sum::<f32>() / (80 * 16) as f32;
    assert!((near - 0.62).abs() < 0.06, "the fill beside the haze is {near}, the haze 0.62");
}

/// A cloud the hole cuts has a smooth, even middle, but it isn't a haze: its light isn't spread over the painted sky,
/// which stays the clear sky's beside it (spread, the cloud's light turned the whole fill grey).
#[test]
fn a_cut_clouds_even_middle_does_not_light_the_painted_sky() {
    let (w, h, edge) = (400usize, 240usize, 160usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let sky = |y: usize| [0.3 + 0.1 * y as f32 / h as f32, 0.4, 0.6];
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = if x < edge {
                sky(y)
            } else if x < 224 && y < 96 {
                [0.85, 0.85, 0.86]
            } else if x < 240 && y < 112 {
                // The cloud's edge: its shapes.
                let lum = if (x / 8 + y / 8).is_multiple_of(2) { 0.9 } else { 0.55 };
                [lum, lum, lum + 0.02]
            } else {
                sky(y)
            };
            img[i * 3..i * 3 + 3].copy_from_slice(&v);
        }
    }
    super::sky_paint::paint(&mut img, &px, (w, h, 3), |_| 200, 1);
    let near = (16..80).flat_map(|y| (96..128).map(move |x| (y, x))).map(|(y, x)| img[(y * w + x) * 3]).sum::<f32>() / (64 * 32) as f32;
    assert!(near < 0.45, "the fill beside the cloud is {near}, the clear sky about 0.32 and the cloud 0.85");
}

/// A wide cloud the hole cuts through its smooth middle, far from its shaped edge, is still a cloud: the pieced fill
/// goes on from it there, not a painted sky met in the cloud's tone.
#[test]
fn a_wide_clouds_smooth_middle_keeps_the_pieced_fill() {
    let (w, h, edge) = (560usize, 240usize, 160usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let sky = |y: usize| [0.3 + 0.1 * y as f32 / h as f32, 0.4, 0.6];
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = if x < edge {
                // The pieced fill, as it came.
                [0.5, 0.5, 0.5]
            } else if x < 400 && y < 128 {
                [0.85, 0.85, 0.86]
            } else if x < 416 && y < 144 {
                // The cloud's far edge: its shapes, 7 blocks from the hole.
                let lum = if (x / 8 + y / 8).is_multiple_of(2) { 0.9 } else { 0.55 };
                [lum, lum, lum + 0.02]
            } else {
                sky(y)
            };
            img[i * 3..i * 3 + 3].copy_from_slice(&v);
        }
    }
    super::sky_paint::paint(&mut img, &px, (w, h, 3), |_| 200, 1);
    let near = (16..96).flat_map(|y| (144..edge).map(move |x| (y, x))).map(|(y, x)| img[(y * w + x) * 3]).sum::<f32>() / (80 * 16) as f32;
    assert!((near - 0.5).abs() < 0.05, "the fill beside the cloud's middle is {near}, the pieced fill 0.5 (painted in the cloud's tone, 0.85)");
}

/// Deep in a hole cut out of a cloudy sky, far from any one cloud's edge, the pieced fill goes on with the clouds
/// instead of a painted sky: three quarters of the picture around is cloud. Farther off the sky is clear, so the
/// picture's sky as a whole is a third cloud (cloud over most of it gives no split at all).
#[test]
fn deep_in_a_hole_in_a_cloudy_sky_the_pieced_fill_goes_on() {
    let (w, h, edge) = (1600usize, 320usize, 400usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let sky = |y: usize| [0.3 + 0.1 * y as f32 / h as f32, 0.4, 0.6];
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let v = if x < edge {
                // The pieced fill, as it came.
                [0.5, 0.5, 0.5]
            } else if x < 912 && y < 224 && !(x / 64 + y / 64).is_multiple_of(4) {
                // Clouds on three tiles of four, each with a cloud's shapes.
                let lum = if (x / 8 + y / 8).is_multiple_of(2) { 0.9 } else { 0.6 };
                [lum, lum, lum + 0.02]
            } else {
                sky(y)
            };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&v);
        }
    }
    super::sky_paint::paint(&mut img, &px, (w, h, 3), |_| 240, 1);
    let deep = (16..160).flat_map(|y| (96..224).map(move |x| (y, x))).map(|(y, x)| img[(y * w + x) * 3]).sum::<f32>() / (144 * 128) as f32;
    assert!((deep - 0.5).abs() < 0.03, "the fill 6 or more blocks from the clouds is {deep}, the pieced fill 0.5 (a painted sky is about 0.33)");
}

/// A mask grown by r: each set pixel spreads r px across and down (a square), no farther.
#[test]
fn a_mask_grows_by_its_radius_each_way() {
    let (w, h) = (30, 20);
    let mut m = vec![false; w * h];
    m[10 * w + 15] = true;
    let g = dilate_mask(&m, w, h, 3);
    for y in 0..h {
        for x in 0..w {
            let inside = (12..=18).contains(&x) && (7..=13).contains(&y);
            assert_eq!(g[y * w + x], inside, "({x}, {y})");
        }
    }
    assert_eq!(dilate_mask(&m, w, h, 0), m);
}

/// A transparent edge's fringe (alpha below 1) and the pixels within `fringe` of it are not
/// sources; the opaque picture past them is.
#[test]
fn the_fringe_of_a_transparent_edge_is_not_copied() {
    let (w, h, ch) = (20, 6, 4);
    // Transparent left of x 5, half at x 5, opaque from x 6.
    let img: Vec<f32> = (0..w * h)
        .flat_map(|i| {
            let a = match i % w {
                0..5 => 0.0,
                5 => 0.5,
                _ => 1.0,
            };
            [0.3, 0.6, 0.9, a]
        })
        .collect();
    let mut source: Vec<bool> = (0..w * h).map(|i| i % w >= 5).collect();
    drop_fringe(&mut source, &img, w, h, ch, 2);
    for x in 0..w {
        assert_eq!(source[2 * w + x], x >= 8, "x {x}");
    }
    // With nothing left it keeps the sources it had.
    let mut thin: Vec<bool> = (0..w * h).map(|i| i % w == 6).collect();
    drop_fringe(&mut thin, &img, w, h, ch, 2);
    assert!(thin[2 * w + 6]);
}

/// The fallback source of a block with no source in its rows lies inside the sources by more
/// than a block's shift, not on their edge.
#[test]
fn a_fallback_source_lies_inside_the_picture() {
    let (w, h) = (64, 100);
    // Sources below row 50 only: block row 6 (rows 48..56) has sources from row 50, and one
    // inside them by more than 4 + 1 rows at row 55.
    let valid: Vec<bool> = (0..w * h).map(|i| i / w >= 50).collect();
    let d = Depth::new(&valid, w, h, 64, 2, 0.0, &[]);
    let s = d.fallback((20, 4)).expect("a fallback");
    assert_eq!(s.1, 55, "{s:?}");
    assert_eq!(d.rows((20, 4)), 2 + 2 * 48, "the rows measured to the sources' edge");
    assert!(valid[s.1 as usize * w + s.0 as usize]);
}

/// Uses: a block copied once (a stretch copied whole) costs nothing more; each further copy of
/// it costs the weight times the patch distance more.
#[test]
fn a_part_copied_more_than_once_costs_more() {
    let mut u = solver::Uses::new(20, 20, 2, 0.5);
    // Block (0, 0) copied whole once: 4 targets, one per pixel.
    let mut nnf = vec![(0, 0), (1, 0), (0, 1), (1, 1)];
    u.count(&nnf);
    assert_eq!(u.factor((0, 0)), 1.0);
    // ... and three more times over: 16 targets in all.
    nnf.extend(std::iter::repeat_n([(0, 0), (1, 0), (0, 1), (1, 1)], 3).flatten());
    u.count(&nnf);
    assert_eq!(u.factor((1, 1)), 1.0 + 0.5 * 3.0);
    assert_eq!(u.factor((5, 5)), 1.0, "a block nobody copies");
    assert_eq!(u.factor((-3, 2)), 1.0, "off the picture");
}

/// Same depth, in a search: every match a step gives is within the rows its target may copy
/// from, also from a start out of them.
#[test]
fn a_same_depth_fill_takes_matches_only_from_its_rows() {
    let (w, h, ch, r) = (120, 80, 3, 3);
    let mut img = busy(w, h, ch, 5);
    // A strip down the right edge, as along a panorama's border.
    let px: Vec<Px> = (0..w * h).map(|i| if i % w >= 96 && i / w >= 10 { Px::Hole } else { Px::Source }).collect();
    let none = photocraft_raster::Interrupt::NONE;
    let hb = hole_bounds(w, h, &px).unwrap();
    let valid = valid_sources(w, h, r, &px, &none).unwrap();
    let reach = 40;
    let depth = Some(solver::Depth::new(&valid, w, h, reach, 8, 0.0, &[]));
    let mut s = Solver {
        w,
        h,
        ch,
        r: r as i32,
        img: &mut img,
        guide: None,
        mimg: None,
        coherence: 0.0,
        stamp: false,
        blend_edge: false,
        reach: reach as i32,
        depth,
        uses: None,
        px: &px,
        valid: valid.clone(),
        cells: Cells::around(w, r, &px, hb, hb.grow(r, w, h)),
        full: Vec::new(),
        tmom: Vec::new(),
        smom: Vec::new(),
        adapt: Adapt::NONE,
        unadapted_channel: None,
        ctl: none,
    };
    s.prepare(false);
    assert!(s.allowed((100, 40), (70, 46)) && !s.allowed((100, 40), (70, 60)), "8 rows up or down beside the strip");
    let far = (3, 3);
    let mut rng = Rng::new(4);
    let cells: Vec<(usize, usize, usize)> = s.cells.iter().collect();
    for (k, x, y) in cells {
        let t = (x as i32, y as i32);
        let (m, _) = s.pm_step(t, k, (far, 0.0), Some(far), Some(far), 1, &mut rng, w as i32);
        assert!(s.allowed(t, m), "{t:?} took {m:?}");
    }
}

/// Layout only: the guide decides where the bright and dark parts go, and the fill is Classic's
/// otherwise: no guide colour is matched against, so the pieces are the picture's.
#[test]
fn a_layout_only_guide_lays_out_the_hole_and_classic_fills_it() {
    let (w, h, ch) = (120, 96, 3);
    let base = busy(w, h, ch, 6);
    let truth: Vec<f32> = base.iter().enumerate().map(|(i, v)| if i / ch / w < 40 { (v + 0.4).min(1.0) } else { v * 0.5 }).collect();
    let hole = disc(w, h, 60.0, 40.0, 22.0);
    let px = roles(w, h, &hole);
    let none = photocraft_raster::Interrupt::NONE;
    // A guide that is the truth's layout in flat tones: bright above the line, dark below.
    let flat: Vec<f32> = (0..w * h * ch).map(|i| if i / ch / w < 40 { 0.8 } else { 0.2 }).collect();
    let p = CompleteParams { layout_only: true, nearby: true, ..Default::default() };
    let out = complete_guided_owned(w, h, ch, truth.clone(), &px, &flat, 1.0, &p, &none).unwrap().unwrap();
    let mean = |y: usize| (45..75).map(|x| out[(y * w + x) * ch]).sum::<f32>() / 30.0;
    assert!(mean(30) > mean(50) + 0.2, "{} above vs {} below", mean(30), mean(50));
    // Textured like the picture, not flat like the guide.
    let spread = |y: usize| {
        let m = mean(y);
        ((45..75).map(|x| (out[(y * w + x) * ch] - m).powi(2)).sum::<f32>() / 30.0).sqrt()
    };
    assert!(spread(30) > 0.05 && spread(50) > 0.02, "spread {} / {}", spread(30), spread(50));
}

/// A nearby fill stamps: away from the picture its pixels are copies of the picture's, cross-faded
/// only where two copies meet ([`super::seams::feather`]), so it keeps the picture's texture
/// rather than greying it into a blend of near misses.
#[test]
fn a_nearby_fill_keeps_the_texture_away_from_the_picture() {
    let (w, h, ch) = (96, 64, 3);
    let img = busy(w, h, ch, 9);
    let hole = disc(w, h, 48.0, 32.0, 14.0);
    let px = roles(w, h, &hole);
    let none = photocraft_raster::Interrupt::NONE;
    let p = CompleteParams { nearby: true, ..Default::default() };
    let out = complete_masked_owned(w, h, ch, img.clone(), &px, &p, &none).unwrap().unwrap();
    let deep = disc(w, h, 48.0, 32.0, 8.0);
    // Mean step to the right neighbour, over the given pixels.
    let step = |a: &[f32], m: &dyn Fn(usize) -> bool| {
        let v: Vec<f32> =
            (0..w * h).filter(|i| i % w + 1 < w && m(*i)).map(|i| (0..ch).map(|c| (a[(i + 1) * ch + c] - a[i * ch + c]).abs()).sum::<f32>()).collect();
        v.iter().sum::<f32>() / v.len().max(1) as f32
    };
    let ratio = step(&out, &|i| deep[i]) / step(&img, &|i| !hole[i]);
    assert!(ratio > 0.6, "texture deep in the hole is {ratio} of the picture's");
}

/// A pixel from a copy that disagrees with its neighbours' copy takes theirs: the seams around
/// it cost more than none.
#[test]
fn a_lone_copy_that_disagrees_takes_its_neighbours() {
    // Rows 0 and 1: the picture (copy B shows row 0, copy A row 1, two rows down); row 2: the
    // hole, copy A throughout except one pixel from B; row 3: the picture again.
    let (w, h) = (8, 4);
    let mut px = vec![Px::Source; w * h];
    let mut img = vec![0.0f32; w * h];
    for x in 0..w {
        img[x] = if x % 2 == 0 { 0.0 } else { 1.0 };
        img[w + x] = 0.5;
        img[3 * w + x] = 0.5;
    }
    let mut active = vec![false; w * h];
    let mut labels = vec![(0i32, 0i32); w * h];
    for x in 0..w {
        let i = 2 * w + x;
        px[i] = Px::Hole;
        active[i] = true;
        labels[i] = if x == 5 { (0, -2) } else { (0, -1) };
    }
    super::seams::cut(&mut img, &px, w, h, 1, &active, &mut labels);
    assert_eq!(labels[2 * w + 5], (0, -1));
    assert!(img[2 * w..3 * w].iter().all(|v| *v == 0.5), "{:?}", &img[2 * w..3 * w]);
}

/// Relighting (before a fill) evens out a darker edge beside the hole: sky at 0.6 that darkens to 0.5 in the
/// 15 px next to the hole (a panorama's stitched edge) is brought most of the way back up next
/// to the hole, less farther out, and not at all past the band; a textured edge keeps its own.
#[test]
fn relit_edge_stays_near_the_hole() {
    let (w, h) = (400, 300);
    let hole: Vec<bool> = (0..w * h).map(|i| i % w < 100).collect();
    let px: Vec<Px> = hole.iter().map(|o| if *o { Px::Hole } else { Px::Source }).collect();
    let (_, band, cap) = super::relight_params(3, w, h);
    assert!(band > 15, "{band}");
    let sky = |x: usize| if x < 100 { 0.0 } else { 0.6 - 0.1 * (1.0 - ((x - 100) as f32 / 15.0).min(1.0)) };
    let mut img: Vec<f32> = (0..w * h).map(|i| sky(i % w)).collect();
    let before = img.clone();
    let radius = band.div_ceil(8).max(3);
    let relit = super::seams::relight(&mut img, &px, (w, h, 1), &vec![false; w * h], radius, band, cap);
    let at = |v: &[f32], x: usize| v[150 * w + x];
    assert!(at(&img, 101) - at(&before, 101) > 0.04, "{} -> {}", at(&before, 101), at(&img, 101));
    assert!(at(&img, 101) - at(&before, 101) <= cap + 1e-4);
    for x in band + 101..w {
        assert_eq!(at(&img, x).to_bits(), at(&before, x).to_bits(), "column {x}");
    }
    // What it changed goes back as it was.
    relit.put_back(&mut img, 1);
    assert!(img.iter().zip(&before).all(|(a, b)| a.to_bits() == b.to_bits()));
    // A textured edge (a checkerboard 0.2 apart) keeps its pixels.
    let mut tex: Vec<f32> = (0..w * h).map(|i| if hole[i] { 0.0 } else { sky(i % w) + if (i % w + i / w) % 2 == 0 { 0.1 } else { -0.1 } }).collect();
    let tex0 = tex.clone();
    super::seams::relight(&mut tex, &px, (w, h, 1), &vec![false; w * h], radius, band, cap);
    assert!(tex.iter().zip(&tex0).all(|(a, b)| (a - b).abs() < 1e-3));
}

/// The sky rule ([`super::sky::SkyRule`]): a cloud the hole's edge cuts goes on into the hole;
/// over one whose top only grazes the edge, and over sky, the fill copies no cloud. Clear or
/// mostly cloudy skies have no rule.
#[test]
fn a_cut_cloud_goes_on_and_a_grazing_one_gets_sky_above_it() {
    let (w, h, ch, horizon) = (96usize, 96usize, 3usize, 70usize);
    let (sky, cloud, ground) = ([0.2f32, 0.27, 0.42], [0.82f32, 0.82, 0.84], [0.35f32, 0.3, 0.25]);
    let scene = |cut: bool, disc: bool| -> Vec<f32> {
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                if i / w >= horizon {
                    ground
                } else if (cut && x < 20.0 && y < 40.0) || (disc && (x - 60.0).powi(2) + (y - 30.0).powi(2) <= 24.0 * 24.0) {
                    cloud
                } else {
                    sky
                }
            })
            .collect()
    };
    // The hole: a strip along the top, rows 0..6 (the disc's top touches it at row 6).
    let px: Vec<Px> = (0..w * h).map(|i| if i / w < 6 { Px::Hole } else { Px::Source }).collect();
    let img = scene(true, true);
    let k = super::sky::SkyRule::new(&img, &px, w, h, ch, |_| horizon as i32, 1).expect("a sky rule");
    assert!(k.allows((8, 4), (10, 20), w), "over the cut cloud, the cloud goes on");
    assert!(!k.allows((4, 3), (92, 60), w), "with cloud, not sky");
    assert!(!k.allows((60, 3), (60, 30), w), "over the grazing cloud, no cloud");
    assert!(k.allows((60, 3), (92, 60), w), "but sky");
    assert!(!k.allows((90, 3), (10, 20), w), "over sky, no cloud");
    assert!(super::sky::SkyRule::new(&scene(false, false), &px, w, h, ch, |_| horizon as i32, 1).is_none(), "a clear sky has no rule");
    // A sky that is mostly cloud, with a few gaps of blue: no rule (its gaps are too small to copy).
    let overcast: Vec<f32> = (0..w * h)
        .flat_map(|i| {
            if i / w >= horizon {
                ground
            } else if (i % w) % 16 < 3 {
                sky
            } else {
                cloud
            }
        })
        .collect();
    assert!(super::sky::SkyRule::new(&overcast, &px, w, h, ch, |_| horizon as i32, 1).is_none(), "a mostly cloudy sky has no rule");
}

/// A cloud the hole cuts goes on into it as a rounded body, not a point that tapers to a wisp:
/// the sky beside it no longer takes the cloud's sides.
#[test]
fn a_cut_cloud_goes_on_as_a_body_not_a_point() {
    let (w, h, ch, horizon, r) = (160usize, 120usize, 3usize, 90usize, 3usize);
    let (sky, cloud, ground) = ([0.2f32, 0.27, 0.42], [0.82f32, 0.82, 0.84], [0.35f32, 0.3, 0.25]);
    let img: Vec<f32> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            if i / w >= horizon {
                ground
            } else if ((30.0..54.0).contains(&x) && y < 50.0) || (x - 130.0).powi(2) + (y - 45.0).powi(2) < 64.0 {
                cloud
            } else {
                sky
            }
        })
        .collect();
    // A deep hole over the top 30 rows; the cloud below it is cut along 24 px.
    let px: Vec<Px> = (0..w * h).map(|i| if i / w < 30 { Px::Hole } else { Px::Source }).collect();
    let k = super::sky::SkyRule::new(&img, &px, w, h, ch, |_| horizon as i32, r).expect("a sky rule");
    let (sky_src, cloud_src) = ((100, 70), (40, 45));
    assert!(!k.allows((42, 20), sky_src, w), "well into the hole over the cut, the cloud's body goes on");
    assert!(k.allows((42, 20), cloud_src, w), "as cloud");
    assert!(!k.allows((120, 10), cloud_src, w), "over sky, no cloud");
    assert!(k.allows((60, 8), sky_src, w), "beside the rounded top, sky may go");
}

/// A cloud's copies take only the picture: a hole touching a cloud only at a corner, filled with something bright,
/// never turns up in them (it did, as a flat wedge cut along the hole's edge).
#[test]
fn a_hole_at_a_clouds_corner_never_shows_in_its_copies() {
    let (w, h) = (420, 220);
    let (mut img, mut px) = cloudy_scene(w, h);
    // Where each blob is cloud, about as the stamping tells it (half way from sky to cloud).
    let cloudy = |img: &[f32], i: usize| img[i * 3] > 0.55;
    let before = img.clone();
    // Holes off the clouds' corners: beside a cloud pixel diagonally, beside none straight.
    let mut marked = 0;
    for y in 111..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let straight = [i - 1, i + 1, i - w, i + w].iter().any(|&n| cloudy(&before, n));
            let corner = [i - w - 1, i - w + 1, i + w - 1, i + w + 1].iter().any(|&n| cloudy(&before, n));
            if !cloudy(&before, i) && !straight && corner {
                px[i] = Px::Hole;
                img[i * 3..i * 3 + 3].copy_from_slice(&[0.95, 0.75, 0.75]);
                marked += 1;
            }
        }
    }
    assert!(marked > 0, "the scene has cloud corners");
    super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7);
    // The sky is bluer than red and the clouds grey: only the marks are redder.
    let copied = (0..w * h).filter(|&i| i / w < 110 && img[i * 3] > img[i * 3 + 2] + 0.05).count();
    assert_eq!(copied, 0, "pixels of the holes' fill copied into the sky");
}

/// A sky with a few clouds low down (known) and a wide hole across its top.
fn cloudy_scene(w: usize, h: usize) -> (Vec<f32>, Vec<Px>) {
    let mut img = vec![0.0f32; w * h * 3];
    let blobs: [(f32, f32, f32); 5] = [(40.0, 170.0, 14.0), (120.0, 160.0, 18.0), (210.0, 175.0, 12.0), (300.0, 165.0, 16.0), (360.0, 150.0, 10.0)];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32, y as f32);
            let sky = [0.2 + 0.1 * fy / h as f32, 0.28 + 0.1 * fy / h as f32, 0.5];
            let c = blobs
                .iter()
                .map(|&(cx, cy, r)| (1.0 - ((fx - cx).powi(2) / (1.6 * r).powi(2) + (fy - cy).powi(2) / r.powi(2)).sqrt()).clamp(0.0, 1.0))
                .fold(0.0f32, f32::max);
            let a = (c * 3.0).min(1.0);
            let p = (y * w + x) * 3;
            for k in 0..3 {
                img[p + k] = sky[k] + (0.88 - sky[k]) * a;
            }
        }
    }
    let px: Vec<Px> = (0..w * h).map(|i| if i / w < 110 { Px::Hole } else { Px::Source }).collect();
    // The hole starts as clear sky (as a fill without clouds left it).
    for i in 0..w * h {
        if px[i] == Px::Hole {
            let y = (i / w) as f32;
            img[i * 3..i * 3 + 3].copy_from_slice(&[0.2 + 0.1 * y / h as f32, 0.28 + 0.1 * y / h as f32, 0.5]);
        }
    }
    (img, px)
}
/// Whole clouds go into a wide stretch of filled sky, kept off the picture, and change with the
/// seed; a narrow hole has no room for one.
#[test]
fn clouds_go_into_a_wide_filled_sky_and_nowhere_else() {
    let (w, h) = (420, 220);
    let (mut img, px) = cloudy_scene(w, h);
    let before = img.clone();
    let n = super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7).len();
    assert!(n >= 2, "{n} clouds");
    let bright = (0..w * h).filter(|&i| px[i] == Px::Hole && img[i * 3] > 0.6).count();
    assert!(bright > 200, "cloud in the hole: {bright} px");
    assert!((0..w * h).filter(|&i| px[i] != Px::Hole).all(|i| img[i * 3..i * 3 + 3] == before[i * 3..i * 3 + 3]), "the picture stays");
    // Kept off the picture's edge.
    assert!((0..w).all(|x| (102..110).all(|y| (img[(y * w + x) * 3] - before[(y * w + x) * 3]).abs() < 1e-6)), "clear of the picture");
    // The same seed, the same clouds; another, others.
    let mut again = before.clone();
    super::clouds::stamp(&mut again, &px, (w, h, 3), |_| 200, 8, 7);
    assert!(again == img);
    let mut other = before.clone();
    super::clouds::stamp(&mut other, &px, (w, h, 3), |_| 200, 8, 8);
    assert!(other != img);
}
/// A cap goes on from the cloud it caps, but fades out toward picture that is anything else: drawn only in the
/// hole, it ended in a straight line along the picture's edge wherever it reached past its cloud.
#[test]
fn a_cloud_cap_fades_out_toward_picture_that_is_not_its_cloud() {
    let (lw, lh) = (20, 16);
    // The picture is the top four rows and the hole the rest; cloud 3 is cells 2..6 of the picture's last row.
    let known: Vec<bool> = (0..lw * lh).map(|c| c / lw < 4).collect();
    let ids: Vec<u32> = (0..lw * lh).map(|c| if c / lw == 3 && (2..6).contains(&(c % lw)) { 3 } else { super::sky::NONE }).collect();
    let m = super::clouds::cap_matte(&known, |c| ids[c] == 3, lw, lh);
    let at = |x: usize, y: usize| m[y * lw + x];
    assert_eq!(at(4, 4), 1.0, "goes on from its cloud");
    assert_eq!(at(4, 6), 1.0, "and on below it");
    assert!(at(15, 4) < 0.1, "beside the picture's sky: {}", at(15, 4));
    assert!(at(15, 4) < at(15, 7) && at(15, 7) < 1.0, "fading in away from it: {} {}", at(15, 4), at(15, 7));
    assert_eq!(at(15, 15), 1.0, "far from the picture");
}

#[test]
fn a_narrow_hole_gets_no_stamp() {
    let (w, h) = (420, 220);
    let (mut img, _) = cloudy_scene(w, h);
    let px: Vec<Px> = (0..w * h).map(|i| if i / w < 6 { Px::Hole } else { Px::Source }).collect();
    assert!(super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7).is_empty());
}

/// A coloured bright blob (a lens flare) is not a cloud: none is stamped from it.
#[test]
fn a_lens_flare_is_not_stamped_as_a_cloud() {
    let (w, h) = (420, 220);
    let (mut img, px) = cloudy_scene(w, h);
    for p in img.as_chunks_mut::<3>().0 {
        if p[0] > 0.6 {
            *p = [0.6, 0.8, 0.62];
        }
    }
    assert!(super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7).is_empty());
}

/// A pale flare, near grey by its mean but tinted green over a blue sky, is not a cloud either.
#[test]
fn a_pale_green_flare_is_not_stamped_as_a_cloud() {
    let (w, h) = (420, 220);
    let (mut img, px) = cloudy_scene(w, h);
    for p in img.as_chunks_mut::<3>().0 {
        if p[0] > 0.6 {
            *p = [0.55, 0.62, 0.55];
        }
    }
    assert!(super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7).is_empty());
}

/// A panorama's margin, filled a little lighter than the picture's sky: it takes the picture's
/// tone at the edge; farther out, the fill and the picture stay as they were.
#[test]
fn a_margin_takes_the_pictures_tone_at_the_edge() {
    let (w, h, edge) = (300usize, 160usize, 150usize);
    let sky = |y: usize| [0.2 + 0.1 * y as f32 / h as f32, 0.28 + 0.1 * y as f32 / h as f32, 0.5];
    let blob = |x: usize, y: usize, (cx, cy, r): (f32, f32, f32)| {
        (1.0 - ((x as f32 - cx).powi(2) / (1.6 * r).powi(2) + (y as f32 - cy).powi(2) / r.powi(2)).sqrt()).clamp(0.0, 1.0)
    };
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let base = sky(y);
            let c = if x < edge {
                base.map(|v| v + 0.06)
            } else {
                let a = (blob(x, y, (edge as f32, 50.0, 18.0)).max(blob(x, y, (240.0, 90.0, 14.0))) * 3.0).min(1.0);
                [0, 1, 2].map(|k| base[k] + (0.88 - base[k]) * a)
            };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&c);
        }
    }
    let before = img.clone();
    let changed = super::sky_edges::finish(&mut img, &px, (w, h, 3), &vec![150; w], 2);
    assert!(changed > 0);
    let at = |v: &[f32], x: usize, y: usize| v[(y * w + x) * 3];
    let step = |v: &[f32]| (at(v, edge - 2, 120) - at(v, edge + 3, 120)).abs();
    assert!(step(&img) < step(&before) / 2.0, "the step of light at the edge: {} then {}", step(&before), step(&img));
    assert!((at(&img, 5, 120) - at(&before, 5, 120)).abs() < 1e-4, "far out, the fill stays");
    assert!((edge..w).all(|x| (0..h).all(|y| at(&img, x, y) == at(&before, x, y))), "the picture stays");
}

/// A fill whose tone against the picture changes faster along the edge than the edge's tone is averaged over (bands
/// of rows a little lighter, then as light): no line is left at the edge in either band.
#[test]
fn a_tone_that_changes_along_the_edge_leaves_no_line() {
    let (w, h, edge) = (300usize, 600usize, 150usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let base = [0.22, 0.3, 0.5];
            let lift = if x < edge && (y / 40).is_multiple_of(2) { 0.06 } else { 0.0 };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&base.map(|v| v + lift));
        }
    }
    let before = img.clone();
    super::sky_edges::finish(&mut img, &px, (w, h, 3), &vec![h as i32; w], 2);
    let at = |v: &[f32], x: usize, y: usize| v[(y * w + x) * 3];
    for y in [100, 140, 300, 340] {
        let step = |v: &[f32]| (at(v, edge - 1, y) - at(v, edge, y)).abs();
        assert!(step(&img) < 0.015, "row {y}: the step at the edge {} then {}", step(&before), step(&img));
    }
}

/// A fill a little darker over its last few px before the picture (a dark line along a panorama's edge) takes the
/// picture's tone right up to it.
#[test]
fn a_dark_line_at_the_edge_of_the_fill_is_taken_off() {
    let (w, h, edge) = (300usize, 400usize, 150usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let base = [0.22, 0.3, 0.5];
            let dip = if x < edge && edge - x <= 8 { 0.04 * (1.0 - (edge - x - 1) as f32 / 8.0) } else { 0.0 };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&base.map(|v| v - dip));
        }
    }
    super::sky_edges::finish(&mut img, &px, (w, h, 3), &vec![h as i32; w], 2);
    let at = |x: usize, y: usize| img[(y * w + x) * 3];
    for y in [100, 200, 300] {
        assert!((at(edge - 1, y) - at(edge, y)).abs() < 0.01, "row {y}: {} beside the picture's {}", at(edge - 1, y), at(edge, y));
    }
}

/// A tall cloud on a panorama's edge leaves no line of the fill unmatched: the rows beside the
/// cloud take the picture's tone as the clear rows do, so the fill shows no streak.
#[test]
fn a_cloud_on_the_edge_leaves_no_streak() {
    let (w, h, edge) = (300usize, 220usize, 150usize);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let base = [0.22 + 0.05 * y as f32 / h as f32, 0.3, 0.5];
            let c = if x < edge {
                base.map(|v| v + 0.06)
            } else if (30..170).contains(&y) && x < edge + 40 {
                [0.88; 3]
            } else {
                base
            };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&c);
        }
    }
    let before = img.clone();
    super::sky_edges::finish(&mut img, &px, (w, h, 3), &vec![h as i32; w], 2);
    let change = |y: usize| img[(y * w + edge - 3) * 3] - before[(y * w + edge - 3) * 3];
    assert!(change(10) < -0.03, "a clear row takes the picture's tone: {}", change(10));
    assert!((change(100) - change(10)).abs() < 0.02, "a row beside the cloud too: {} and {}", change(100), change(10));
}

/// A lens flare in the known sky is never copied into the hole; clear sky still is.
#[test]
fn a_lens_flare_is_never_a_source() {
    let (w, h) = (420, 220);
    let (mut img, px) = cloudy_scene(w, h);
    for y in 184..197 {
        for x in 294..307 {
            if (x as f32 - 300.0).hypot(y as f32 - 190.0) <= 6.0 {
                img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0.55, 0.62, 0.55]);
            }
        }
    }
    let rule = super::sky::SkyRule::new(&img, &px, w, h, 3, |_| 200, 2).expect("a sky with a clear split");
    let target = (10, 5);
    assert!(!rule.allows(target, (300, 190), w), "the flare is not copied");
    assert!(rule.allows(target, (400, 128), w), "clear sky is");
}

/// A cloud the picture's edge cuts along a margin goes on past the edge (a whole cloud of the
/// picture laid over the cut), where clear sky met it before; a margin away from it gets none.
#[test]
fn a_cloud_cut_by_a_margin_goes_on_past_the_edge() {
    let (w, h, edge) = (420usize, 220usize, 160usize);
    let blob = |x: usize, y: usize, (cx, cy, r): (f32, f32, f32)| {
        (1.0 - ((x as f32 - cx).powi(2) / (1.6 * r).powi(2) + (y as f32 - cy).powi(2) / r.powi(2)).sqrt()).clamp(0.0, 1.0)
    };
    let clouds = [(edge as f32, 110.0, 16.0), (300.0, 160.0, 12.0), (380.0, 120.0, 10.0), (260.0, 70.0, 10.0)];
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let t = y as f32 / h as f32;
            let sky = [0.2 + 0.1 * t, 0.28 + 0.1 * t, 0.5];
            let a = if x < edge { 0.0 } else { (clouds.iter().map(|&c| blob(x, y, c)).fold(0.0, f32::max) * 3.0).min(1.0) };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0, 1, 2].map(|k| sky[k] + (0.88 - sky[k]) * a));
        }
    }
    let before = img.clone();
    super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7);
    let at = |v: &[f32], x: usize, y: usize| v[(y * w + x) * 3];
    assert!(at(&img, edge - 6, 110) > at(&before, edge - 6, 110) + 0.1, "the cut cloud goes on past the edge");
    assert!((edge..w).all(|x| (0..h).all(|y| at(&img, x, y) == at(&before, x, y))), "the picture stays");
}

/// A faint cloud the edge cuts gets no cap: the nearest whole cloud is far brighter, and laid over the cut it was a
/// bright cloud that ended at the picture's edge.
#[test]
fn a_faint_cut_cloud_gets_no_bright_cap() {
    let (w, h, edge) = (420usize, 220usize, 160usize);
    let blob = |x: usize, y: usize, (cx, cy, r): (f32, f32, f32)| {
        (1.0 - ((x as f32 - cx).powi(2) / (1.6 * r).powi(2) + (y as f32 - cy).powi(2) / r.powi(2)).sqrt()).clamp(0.0, 1.0)
    };
    let clouds = [(300.0, 160.0, 12.0), (380.0, 120.0, 10.0), (260.0, 70.0, 10.0)];
    let faint = (edge as f32, 110.0, 16.0);
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let t = y as f32 / h as f32;
            let sky = [0.2 + 0.1 * t, 0.28 + 0.1 * t, 0.5];
            let (bright, dim) = if x < edge {
                (0.0, 0.0)
            } else {
                ((clouds.iter().map(|&c| blob(x, y, c)).fold(0.0, f32::max) * 3.0).min(1.0), (blob(x, y, faint) * 3.0).min(1.0))
            };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0, 1, 2].map(|k| {
                let v = sky[k] + (0.62 - sky[k]) * dim;
                v + (0.88 - v) * bright
            }));
        }
    }
    let before = img.clone();
    super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7);
    let at = |v: &[f32], x: usize, y: usize| v[(y * w + x) * 3];
    let brightest = (100..120).flat_map(|y| (edge - 8..edge).map(move |x| (x, y))).map(|(x, y)| at(&img, x, y)).fold(0.0, f32::max);
    assert!(brightest < 0.7, "beside the faint cut the fill reaches {brightest}, the faint cloud 0.62 and the whole clouds 0.88");
    assert!((edge..w).all(|x| (0..h).all(|y| at(&img, x, y) == at(&before, x, y))), "the picture stays");
}

/// No stamp meets the picture where the picture is clear sky: beside the cut cloud it goes on, but
/// along the rest of the edge the fill next to the picture's blue sky stays sky (a cloud laid over
/// the cut was drawn on there too and ended in a flat line along the old edge).
#[test]
fn a_stamp_never_meets_the_pictures_clear_sky() {
    let (w, h, edge) = (420usize, 220usize, 160usize);
    let blob = |x: usize, y: usize, (cx, cy, r): (f32, f32, f32)| {
        (1.0 - ((x as f32 - cx).powi(2) / (1.6 * r).powi(2) + (y as f32 - cy).powi(2) / r.powi(2)).sqrt()).clamp(0.0, 1.0)
    };
    // A small cut cloud (a whole one of the picture laid over it is bigger than the cut) and whole clouds to copy.
    let clouds = [(edge as f32, 110.0, 8.0), (300.0, 160.0, 14.0), (380.0, 120.0, 12.0), (260.0, 70.0, 16.0)];
    let px: Vec<Px> = (0..w * h).map(|i| if i % w < edge { Px::Hole } else { Px::Source }).collect();
    let mut img = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let t = y as f32 / h as f32;
            let sky = [0.2 + 0.1 * t, 0.28 + 0.1 * t, 0.5];
            let a = if x < edge { 0.0 } else { (clouds.iter().map(|&c| blob(x, y, c)).fold(0.0, f32::max) * 3.0).min(1.0) };
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0, 1, 2].map(|k| sky[k] + (0.88 - sky[k]) * a));
        }
    }
    let before = img.clone();
    super::clouds::stamp(&mut img, &px, (w, h, 3), |_| 200, 8, 7);
    let at = |v: &[f32], x: usize, y: usize| v[(y * w + x) * 3];
    let clear = |y: usize| (y.saturating_sub(1)..=(y + 1).min(h - 1)).all(|y| at(&before, edge, y) < 0.38);
    let met: Vec<usize> = (0..190).filter(|&y| clear(y) && at(&img, edge - 1, y) != at(&before, edge - 1, y)).collect();
    assert!(met.is_empty(), "stamped right beside the picture's clear sky at rows {met:?}");
}

/// The frayed opaque band a stitch leaves beside a panorama's empty edge is taken into the fill; a clear hole inside the
/// picture takes none.
#[test]
fn a_stitched_edges_frayed_band_is_taken_into_the_fill() {
    // A panorama's empty left edge (clear, reaching the border), then a frayed opaque band, then the picture; and a
    // clear hole inside the picture.
    let (w, h, ch) = (60usize, 20usize, 4usize);
    let mut img = vec![0.5f32; w * h * ch];
    let mut hole = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let inside = (40..44).contains(&x) && (8..12).contains(&y);
            img[(y * w + x) * ch + 3] = if x < 10 || inside { 0.0 } else { 1.0 };
            hole[y * w + x] = x < 10 || inside;
        }
    }
    let mut cover: Vec<f32> = hole.iter().map(|h| if *h { 1.0 } else { 0.0 }).collect();
    assert!(super::take_fringe(&mut hole, &mut cover, &img, (w, h, ch), 2, 4) > 0);
    assert!((10..14).all(|x| hole[5 * w + x] && cover[5 * w + x] == 1.0), "the band beside the empty edge is filled");
    assert!(!hole[5 * w + 15], "past the band the picture stays");
    assert!(!hole[10 * w + 38] && !hole[10 * w + 45], "a clear hole inside the picture takes no band");
    // Without the band, an opaque edge stays as it was.
    let mut plain: Vec<bool> = (0..w * h).map(|i| i % w < 10).collect();
    let mut plain_cover: Vec<f32> = plain.iter().map(|h| if *h { 1.0 } else { 0.0 }).collect();
    assert_eq!(super::take_fringe(&mut plain, &mut plain_cover, &img, (w, h, ch), 2, 0), 0);
}

/// A transparent edge's fringe beside the fill area (its alpha fading out over a few px) is taken
/// into the fill; the opaque picture is not, nor a soft pixel away from the fill area.
#[test]
fn a_transparent_edges_fringe_is_taken_into_the_fill() {
    let (w, h, ch) = (60usize, 20usize, 4usize);
    let mut img = vec![0.5f32; w * h * ch];
    let mut hole = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            img[(y * w + x) * ch + 3] = if x < 20 {
                0.0
            } else if x < 24 {
                (x - 19) as f32 / 5.0
            } else {
                1.0
            };
            hole[y * w + x] = x < 20;
        }
    }
    img[(10 * w + 50) * ch + 3] = 0.5;
    let mut cover: Vec<f32> = hole.iter().map(|h| if *h { 1.0 } else { 0.0 }).collect();
    assert!(super::take_fringe(&mut hole, &mut cover, &img, (w, h, ch), 2, 0) > 0);
    assert!((20..24).all(|x| hole[5 * w + x] && cover[5 * w + x] == 1.0), "the fringe is filled");
    assert!(!hole[5 * w + 40], "the opaque picture is not");
    assert!(!hole[10 * w + 50], "a soft pixel away from the fill area is not");
}

/// Stamping a model's layout, the horizon in the hole follows the layout: a ridge that the model
/// carries up into the hole is where the fill measures depth from there, not a line run straight
/// across from the picture, which dropped the ridge. The model's ridge rises as a ridge does, a
/// row in four (the horizon is followed at most a row in three).
#[test]
fn a_stamped_fills_horizon_follows_the_models_ridge_into_the_hole() {
    let (w, h, ch) = (256usize, 64usize, 3usize);
    // Sky above row 40, ground below, with a little texture; the hole is from x 160 on.
    let ground = |x: usize, y: usize, top: usize| if y >= top { 0.1 + 0.02 * ((x * 7 + y * 3) % 5) as f32 } else { 0.8 };
    let ridge = |x: usize| if x >= 160 { 40 - (x - 160) / 4 } else { 40 };
    let mut img = vec![0.0f32; w * h * ch];
    let mut guide = vec![0.0f32; w * h * ch];
    let mut hole = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (v, g) = (ground(x, y, 40), ground(x, y, ridge(x)));
            img[i * ch..(i + 1) * ch].fill(v);
            guide[i * ch..(i + 1) * ch].fill(g);
            if x >= 160 {
                hole[i] = true;
            }
        }
    }
    let laid = find_horizon_through(&img, &hole, &guide, w, h, ch, ch).expect("a horizon through the layout");
    let across = find_horizon(&img, &hole, w, h, ch, ch, None);
    // At x 232 the model's ridge is at row 22.
    assert!((laid[232] - 22.0).abs() < 5.0, "the horizon follows the model's ridge in the hole: {}", laid[232]);
    if let Some(across) = across {
        assert!((laid[232] - 22.0).abs() < (across[232] - 22.0).abs(), "closer to the ridge than a line across: {} vs {}", laid[232], across[232]);
    }
}

/// Evened to the edge, a fill a step darker than the picture all round comes up to it: no line
/// at the edge, and the middle of the hole eases to the picture's level too.
#[test]
fn a_fill_evened_to_the_edge_meets_the_picture() {
    let (w, h, ch) = (64usize, 48usize, 3usize);
    let hole: Vec<bool> = (0..w * h).map(|i| (16..48).contains(&(i % w)) && (12..36).contains(&(i / w))).collect();
    let given = vec![0.6f32; w * h * ch];
    let mut fill: Vec<f32> = (0..w * h).flat_map(|i| [if hole[i] { 0.4 } else { 0.6 }; 3]).collect();
    even_to_edge(&mut fill, &given, &hole, w, h, ch, ch);
    for (i, px) in fill.chunks(ch).enumerate() {
        assert!((px[0] - 0.6).abs() < 0.01, "pixel {i}: {}", px[0]);
    }
}
