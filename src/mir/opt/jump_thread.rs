use crate::mir::{MirInst, MirOptStats};

/// Threads jumps directly through trivial boolean join labels (`Label(L); JumpIfZero(r, L_false)`
/// or `Label(L); Jump(L_next)`), collapsing short-circuit `&&`/`||` and inlined predicate diamonds.
pub(super) fn pass_jump_threading_into(
    mir: &[MirInst],
    out: &mut Vec<MirInst>,
    stats: &mut MirOptStats,
) {
    let mut max_lbl = 0u16;
    let mut has_any_lbl = false;
    for &inst in mir {
        match inst {
            MirInst::Label(l) => {
                has_any_lbl = true;
                max_lbl = max_lbl.max(l);
            }
            MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                max_lbl = max_lbl.max(l);
            }
            _ => {}
        }
    }
    if !has_any_lbl {
        out.clear();
        out.extend_from_slice(mir);
        return;
    }

    let lbl_cap = max_lbl as usize + 1;
    let mut label_pos = vec![usize::MAX; lbl_cap];
    for (idx, &inst) in mir.iter().enumerate() {
        if let MirInst::Label(l) = inst {
            label_pos[l as usize] = idx;
        }
    }

    let mut forward_lbl: Vec<Option<u16>> = vec![None; lbl_cap];
    let mut cond_joins: Vec<Option<(u16, u16, usize)>> = vec![None; lbl_cap];
    for (lbl_usize, &pos) in label_pos.iter().enumerate() {
        if pos == usize::MAX {
            continue;
        }
        let lbl = lbl_usize as u16;
        match mir.get(pos + 1) {
            Some(&MirInst::Jump(next_lbl)) if next_lbl != lbl => {
                forward_lbl[lbl_usize] = Some(next_lbl);
            }
            Some(&MirInst::JumpIfZero {
                cond_reg,
                target_label,
            }) if target_label != lbl => {
                cond_joins[lbl_usize] = Some((cond_reg, target_label, pos + 2));
            }
            _ => {}
        }
    }

    let mut fallthrough_labels: Vec<Option<u16>> = vec![None; mir.len() + 1];
    let mut has_fallthrough = false;
    out.clear();
    out.extend_from_slice(mir);

    for i in 0..out.len() {
        match out[i] {
            MirInst::Jump(target) => {
                if let Some(&Some(fwd)) = forward_lbl.get(target as usize) {
                    out[i] = MirInst::Jump(fwd);
                    stats.branches_folded += 1;
                    continue;
                }
                if i > 0 {
                    if let Some(&Some((cond_reg, false_lbl, fallthrough_idx))) =
                        cond_joins.get(target as usize)
                    {
                        if let MirInst::LoadImm { dst, imm } = out[i - 1] {
                            if dst == cond_reg {
                                if imm == 0 {
                                    out[i] = MirInst::Jump(false_lbl);
                                    stats.branches_folded += 1;
                                } else if fallthrough_idx <= mir.len() {
                                    let ft_lbl = if let Some(existing) =
                                        fallthrough_labels[fallthrough_idx]
                                    {
                                        existing
                                    } else {
                                        let assigned = if let Some(&MirInst::Label(existing)) =
                                            mir.get(fallthrough_idx)
                                        {
                                            existing
                                        } else {
                                            max_lbl = max_lbl.saturating_add(1);
                                            max_lbl
                                        };
                                        fallthrough_labels[fallthrough_idx] = Some(assigned);
                                        has_fallthrough = true;
                                        assigned
                                    };
                                    if ft_lbl != target {
                                        out[i] = MirInst::Jump(ft_lbl);
                                        stats.branches_folded += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                if let Some(&Some(fwd)) = forward_lbl.get(target_label as usize) {
                    out[i] = MirInst::JumpIfZero {
                        cond_reg,
                        target_label: fwd,
                    };
                    stats.branches_folded += 1;
                }
            }
            _ => {}
        }
    }

    if !has_fallthrough {
        return;
    }

    let mut spliced = Vec::with_capacity(out.len() + 8);
    for (idx, inst) in out.drain(..).enumerate() {
        if let Some(new_lbl) = fallthrough_labels[idx] {
            if !matches!(mir.get(idx), Some(MirInst::Label(l)) if *l == new_lbl) {
                spliced.push(MirInst::Label(new_lbl));
            }
        }
        spliced.push(inst);
    }
    if let Some(end_lbl) = fallthrough_labels[mir.len()] {
        spliced.push(MirInst::Label(end_lbl));
    }
    *out = spliced;
}
