use super::{Q, q};
use num_traits::{Signed, Zero};

fn trim(p: &mut Vec<Q>) {
    while p.last().is_some_and(Zero::is_zero) {
        p.pop();
    }
}
fn variations(signs: &[bool]) -> usize {
    signs.windows(2).filter(|w| w[0] != w[1]).count()
}

fn positive_roots(mut p: Vec<Q>) -> usize {
    let mut next: Vec<_> = p
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, v)| v * q(i as f64))
        .collect();
    let mut zero = vec![];
    let mut infinity = vec![];
    loop {
        if !p[0].is_zero() {
            zero.push(p[0].is_negative())
        }
        infinity.push(p.last().unwrap().is_negative());
        if next.is_empty() {
            break;
        }
        while p.len() >= next.len() {
            let k = p.len() - next.len();
            let scale = p.last().unwrap() / next.last().unwrap();
            for (a, b) in p[k..].iter_mut().zip(&next) {
                *a -= &scale * b
            }
            trim(&mut p);
        }
        (p, next) = (next, p.into_iter().map(|v| -v).collect());
    }
    variations(&zero) - variations(&infinity)
}

fn nonnegative(mut p: Vec<Q>) -> bool {
    trim(&mut p);
    let Some(i) = p.iter().position(|v| !v.is_zero()) else {
        return true;
    };
    if p[i].is_negative() || p.last().unwrap().is_negative() {
        return false;
    }
    p.iter().all(|v| !v.is_negative()) || positive_roots(p.split_off(i)) <= 1
}

pub(super) fn below(y: &[Q; 4], x: &[Q; 2], bound: Q) -> bool {
    let c: Vec<_> = y
        .iter()
        .zip([1., 3., 3., 1.])
        .map(|(v, w)| v * q(w))
        .collect();
    if bound.is_zero() {
        return nonnegative(c.into_iter().map(|v| -v).collect());
    }
    if bound.is_negative() && !nonnegative(c.iter().map(|v| -v).collect()) {
        return false;
    }
    let mut p: Vec<_> = [1., 7., 21., 35., 35., 21., 7., 1.]
        .into_iter()
        .map(|w| q(w) * &bound * &bound)
        .collect();
    for (i, a) in c.iter().enumerate() {
        for (j, b) in c.iter().enumerate() {
            for (k, v) in x.iter().enumerate() {
                p[i + j + k] -= a * b * v;
            }
        }
    }
    if bound.is_negative() {
        p.iter_mut().for_each(|v| *v = -&*v)
    }
    nonnegative(p)
}
