//! The response and the scans allocate nothing per call: after set-up, sums
//! of four channels scanned on a line and on a square, their peaks taken
//! under priors, the peaks' scatters read from own places, each own place's
//! peak named, the peaks' resolutions and observed extents read, the
//! response read at regions,
//! sightings made and the calibration replaced, and the two dispersions, are
//! counted by a global
//! allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::array::{Layout, LineArray};
use brenn_acoustics::calibration::Calibration;
use brenn_acoustics::pair_response::{
    DirectionScan, LineScan, Peak, Scan, Scatter, direction_dispersion, dispersion,
};
use brenn_acoustics::pair_spectra::{PairBand, PairSums};
use brenn_acoustics::region::{AngleBox, Ball, Cone, Extents, Region, Resolution};
use brenn_acoustics::spectrum::Complex;
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const SCALE: f32 = 16000.0 / 343.0;
const SUMS: usize = 40;
const BLANK_SCATTER: Scatter = Scatter {
    spread: 0.0,
    looks: 0,
};

#[test]
fn scanning_and_reading_peaks_allocate_nothing() {
    let array = LineArray::new(4, 1.54).unwrap();
    let layout = array.layout(SCALE).unwrap();
    let band = PairBand::all(4, 256, 10, 128).unwrap();
    let identity = Calibration::identity(4, 2).unwrap();
    let phases: Vec<f32> = (0..8).map(|j| 0.1 * j as f32).collect();
    let stated = Calibration::new(4, 2, &[1.0; 8], &phases).unwrap();
    let mut scan = LineScan::new(&layout, &identity, &band, &[1.0; 6], 401).unwrap();
    let values: Vec<Complex> = noise(2 * SUMS * band.len(), 1.0, 11)
        .chunks(2)
        .map(|pair| Complex {
            re: pair[0],
            im: pair[1],
        })
        .collect();
    let mut sums: Vec<PairSums> = (0..SUMS).map(|_| PairSums::new(&band)).collect();
    for (s, chunk) in sums.iter_mut().zip(values.chunks(band.len())) {
        s.set(chunk, 50).unwrap();
    }
    let cone = |degrees: f32, half: f32| -> Region {
        array
            .cone(degrees.to_radians(), half.to_radians())
            .unwrap()
            .into()
    };
    let look = [cone(40.0, 30.0), cone(120.0, 40.0)];
    let discounted = [cone(90.0, 5.0)];
    let own: Vec<Region> = (0..SUMS)
        .map(|i| cone(3.0 * i as f32 + 20.0, 0.0))
        .collect();
    let far: Region = Ball::new([1.0, 2.0, 0.5], 0.0).unwrap().into();
    let blank = Peak {
        place: cone(90.0, 0.0),
        value: 0.0,
        height: 0.0,
    };
    let mut out = [blank; 4];
    let mut work = vec![0.0f32; SUMS];
    let mut scatters = [BLANK_SCATTER; 4];
    let mut resolutions = [Resolution {
        lobe: Extents::Metres(0.0),
        merge: None,
    }; 4];
    let mut observed = [Extents::Metres(0.0); 4];
    let directions: Vec<[f32; 3]> = (0..SUMS)
        .map(|i| {
            let a = (i as f32 * 0.7).to_radians();
            [a.sin(), 0.0, a.cos()]
        })
        .collect();
    let mut angles: Vec<f32> = (0..SUMS).map(|i| i as f32 * 0.01).collect();
    let mut found = 0usize;
    let mut spread = 0.0f32;

    let ((), allocations) = counting_alloc::allocations(|| {
        for (i, s) in sums.iter().enumerate() {
            if i == SUMS / 2 {
                scan.set_calibration(&stated).unwrap();
            }
            scan.scan(s).unwrap();
            let n = scan.peaks(&look, &discounted, 0.26, &mut out).unwrap();
            found += n;
            scan.scatters(
                &out[..n],
                &own,
                &look,
                &discounted,
                &mut work,
                &mut scatters[..n],
            )
            .unwrap();
            scan.resolutions(&out[..n], &mut resolutions[..n]).unwrap();
            scan.observed(&out[..n], &mut observed[..n]).unwrap();
            for ((resolution, peak), seen) in resolutions[..n].iter().zip(&out[..n]).zip(&observed)
            {
                let region = scan
                    .sighted(peak, resolution.lobe.widened(scatters[0].spread))
                    .unwrap();
                spread += scan.angle(&region).unwrap();
                let merge = scan.sighted(peak, resolution.merge.unwrap()).unwrap();
                spread += scan.angle(&merge).unwrap();
                let seen = scan.sighted(peak, *seen).unwrap();
                spread += scan.angle(&seen).unwrap();
            }
            found += scan.peaks(&[], &[], 0.0, &mut out).unwrap();
            spread += scan.response_mut().at(&cone(70.0, 0.0)).unwrap();
            spread += scan.response_mut().at(&far).unwrap();
            spread += scan.angle(&look[1]).unwrap();
        }
        spread += dispersion(&mut angles);
        spread += direction_dispersion(&directions, &mut work);
    });

    assert_eq!(allocations, 0);
    assert!(found > 0 && spread.is_finite());
}

#[test]
fn the_directions_scan_and_belonging_allocate_nothing() {
    let h = 0.025;
    let square = Layout::new(
        &[[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]],
        SCALE,
    )
    .unwrap();
    let band = PairBand::all(4, 256, 10, 128).unwrap();
    let identity = Calibration::identity(4, 2).unwrap();
    let phases: Vec<f32> = (0..8).map(|j| 0.1 * j as f32).collect();
    let stated = Calibration::new(4, 2, &[1.0; 8], &phases).unwrap();
    let mut directions = DirectionScan::new(&square, &identity, &band, &[1.0; 6], 800).unwrap();
    let line = LineArray::new(4, 1.54).unwrap();
    let mut on_line = Scan::new(
        &line.layout(SCALE).unwrap(),
        &identity,
        &band,
        &[1.0; 6],
        401,
    )
    .unwrap();
    let values: Vec<Complex> = noise(2 * SUMS * band.len(), 1.0, 12)
        .chunks(2)
        .map(|pair| Complex {
            re: pair[0],
            im: pair[1],
        })
        .collect();
    let mut sums: Vec<PairSums> = (0..SUMS).map(|_| PairSums::new(&band)).collect();
    for (s, chunk) in sums.iter_mut().zip(values.chunks(band.len())) {
        s.set(chunk, 50).unwrap();
    }
    let toward = |degrees: f32, half: f32| -> Region {
        let a = degrees.to_radians();
        Cone::new([0.0; 3], [a.cos(), a.sin(), 0.3], 0.0, half.to_radians())
            .unwrap()
            .into()
    };
    let a = 300f32.to_radians();
    let boxed: Region = AngleBox::new(
        [0.0; 3],
        [a.cos(), a.sin(), 0.3],
        [0.0, 0.0, 1.0],
        0.6,
        0.2,
        0.4,
        0.3,
    )
    .unwrap()
    .into();
    let look = [toward(40.0, 60.0), toward(200.0, 70.0), boxed];
    let discounted = [toward(90.0, 5.0)];
    let own: Vec<Region> = (0..SUMS).map(|i| toward(9.0 * i as f32, 0.0)).collect();
    let line_own: Vec<Region> = (0..SUMS)
        .map(|i| {
            line.cone((3.0 * i as f32 + 20.0).to_radians(), 0.0)
                .unwrap()
                .into()
        })
        .collect();
    let blank = Peak {
        place: toward(0.0, 0.0),
        value: 0.0,
        height: 0.0,
    };
    let mut out = [blank; 4];
    let mut work = vec![0.0f32; SUMS];
    let mut scatters = [BLANK_SCATTER; 4];
    let mut resolutions = [Resolution {
        lobe: Extents::Metres(0.0),
        merge: None,
    }; 4];
    let mut observed = [Extents::Metres(0.0); 4];
    let mut belong = vec![None; SUMS];
    let mut places = [toward(0.0, 0.0); 4];
    let mut found = 0usize;
    let mut spread = 0.0f32;

    let ((), allocations) = counting_alloc::allocations(|| {
        for (i, s) in sums.iter().enumerate() {
            if i == SUMS / 2 {
                directions.set_calibration(&stated).unwrap();
            }
            directions.scan(s).unwrap();
            let n = directions
                .peaks(&look, &discounted, 0.26, &mut out)
                .unwrap();
            found += n;
            directions
                .scatters(
                    &out[..n],
                    &own,
                    &look,
                    &discounted,
                    &mut work,
                    &mut scatters[..n],
                )
                .unwrap();
            directions
                .resolutions(&out[..n], &mut resolutions[..n])
                .unwrap();
            directions.observed(&out[..n], &mut observed[..n]).unwrap();
            for (((place, peak), resolution), seen) in places
                .iter_mut()
                .zip(&out[..n])
                .zip(&resolutions)
                .zip(&observed)
            {
                *place = directions.sighted(peak, resolution.merge.unwrap()).unwrap();
                spread += directions.direction_of(place).unwrap()[0];
                *place = directions.sighted(peak, *seen).unwrap();
                spread += directions.direction_of(place).unwrap()[0];
                *place = directions
                    .sighted(peak, resolution.lobe.widened(scatters[0].spread))
                    .unwrap();
            }
            directions
                .belonging(&places[..n], &own, &look, &discounted, &mut belong)
                .unwrap();
            found += belong.iter().flatten().count();
            spread += directions.response_mut().at(&toward(70.0, 0.0)).unwrap();
            spread += directions.direction_of(&own[3]).unwrap()[0];

            on_line.scan(s).unwrap();
            let n = on_line.peaks(&[], &[], 0.26, &mut out).unwrap();
            on_line
                .scatters(
                    &out[..n],
                    &line_own,
                    &[],
                    &[],
                    &mut work,
                    &mut scatters[..n],
                )
                .unwrap();
            on_line
                .resolutions(&out[..n], &mut resolutions[..n])
                .unwrap();
            on_line.observed(&out[..n], &mut observed[..n]).unwrap();
            for ((place, peak), resolution) in places.iter_mut().zip(&out[..n]).zip(&resolutions) {
                *place = on_line
                    .sighted(peak, resolution.lobe.widened(scatters[0].spread))
                    .unwrap();
            }
            spread += observed[..n]
                .iter()
                .map(|e| match e {
                    Extents::Sides { toward_axis, .. } => *toward_axis,
                    _ => 0.0,
                })
                .sum::<f32>();
            on_line
                .belonging(&places[..n], &line_own, &[], &[], &mut belong)
                .unwrap();
            found += n;
        }
    });

    assert_eq!(allocations, 0);
    assert!(found > 0 && spread.is_finite());
}
