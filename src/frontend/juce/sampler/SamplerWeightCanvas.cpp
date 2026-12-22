#include "SamplerWeightCanvas.h"
#include "../ui/UIConstants.h"

#include <algorithm>
#include <cmath>
#include <sstream>

SamplerWeightCanvas::SamplerWeightCanvas(IBendableParameters* params,
                                         BendingManager& bending_manager)
    : m_params(params), m_bending(bending_manager) {}

auto SamplerWeightCanvas::set_active_layer(const std::string& layer_name) -> void {
    m_active_layer = layer_name;
    m_baseline_weights.clear();
    m_live_weights.clear();
    m_shape.clear();
    m_min_val = -1.0f;
    m_max_val = 1.0f;

    if (m_params != nullptr && !m_active_layer.empty()) {
        m_baseline_weights = m_params->get_original_layer_weights(m_active_layer);
        m_live_weights = m_params->get_layer_weights(m_active_layer);
        m_shape = m_params->get_layer_shape(m_active_layer);

        float lo = 0.0f;
        float hi = 0.0f;
        bool has_vals = false;
        auto scan = [&](const std::vector<float>& vec) {
            for (float v : vec) {
                if (!std::isfinite(v)) {
                    continue;
                }
                if (!has_vals) {
                    lo = v;
                    hi = v;
                    has_vals = true;
                } else {
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
        };
        scan(m_baseline_weights);
        scan(m_live_weights);
        if (has_vals) {
            const float abs_max = std::max({std::abs(lo), std::abs(hi), 0.1f}) * 1.35f;
            m_min_val = -abs_max;
            m_max_val = abs_max;
        }
    }
    repaint();
}

auto SamplerWeightCanvas::paint(juce::Graphics& g) -> void {
    const auto bounds = getLocalBounds().toFloat();
    g.setColour(UIConstants::Canvas::inner_canvas);
    g.fillRect(bounds);

    // Subtle grid & zero line
    g.setColour(UIConstants::Canvas::grid_minor);
    for (int i = 1; i < 8; ++i) {
        const float x = bounds.getX() + (bounds.getWidth() * static_cast<float>(i)) / 8.0f;
        g.drawVerticalLine(static_cast<int>(x), bounds.getY() + 28.0f, bounds.getBottom() - 6.0f);
    }
    const float mid_y = bounds.getCentreY() + 10.0f;
    g.setColour(UIConstants::Canvas::grid_major);
    g.drawHorizontalLine(static_cast<int>(mid_y), bounds.getX() + 6.0f, bounds.getRight() - 6.0f);

    if (m_active_layer.empty() || m_live_weights.empty()) {
        g.setColour(UIConstants::Colors::text_muted);
        g.setFont(juce::FontOptions(UIConstants::Typography::font_heading));
        g.drawText("No promoted transformer weights loaded (export with --bend-mode delegate)",
                   getLocalBounds(), juce::Justification::centred);
        g.setColour(UIConstants::Canvas::border);
        g.drawRect(bounds.reduced(0.5f), 1.0f);
        return;
    }

    // Refresh live weights from backend if not actively dragging
    if (!m_is_dragging && m_params != nullptr) {
        auto fresh = m_params->get_layer_weights(m_active_layer);
        if (!fresh.empty()) {
            m_live_weights = std::move(fresh);
        }
    }

    const auto plot = bounds.withTrimmedTop(30.0f).reduced(10.0f, 8.0f);
    const float range = std::max(1e-5f, m_max_val - m_min_val);
    auto val_to_y = [&](float v) -> float {
        const float norm = std::clamp((v - m_min_val) / range, 0.0f, 1.0f);
        return plot.getBottom() - norm * plot.getHeight();
    };

    auto build_polyline = [&](const std::vector<float>& vec, juce::Path& path) {
        if (vec.empty()) {
            return;
        }
        const int n = static_cast<int>(vec.size());
        const int step = std::max(1, n / 1024);
        bool started = false;
        for (int i = 0; i < n; i += step) {
            const float x =
                plot.getX() +
                (static_cast<float>(i) / static_cast<float>(std::max(1, n - 1))) * plot.getWidth();
            const float y = val_to_y(vec[static_cast<size_t>(i)]);
            if (!started) {
                path.startNewSubPath(x, y);
                started = true;
            } else {
                path.lineTo(x, y);
            }
        }
        if (n > 1) {
            path.lineTo(plot.getRight(), val_to_y(vec.back()));
        }
    };

    // Baseline ghost curve
    if (m_baseline_weights.size() == m_live_weights.size()) {
        juce::Path base_path;
        build_polyline(m_baseline_weights, base_path);
        g.setColour(UIConstants::Colors::text_muted.withAlpha(0.35f));
        g.strokePath(base_path, juce::PathStrokeType(1.25f));
    }

    // Live bent curve
    juce::Path live_path;
    build_polyline(m_live_weights, live_path);
    g.setColour(UIConstants::Colors::lilac);
    g.strokePath(live_path, juce::PathStrokeType(2.0f));

    // Header badge
    std::ostringstream ss;
    ss << m_active_layer << "  [";
    for (size_t i = 0; i < m_shape.size(); ++i) {
        if (i > 0) {
            ss << "x";
        }
        ss << m_shape[i];
    }
    if (m_shape.empty()) {
        ss << m_live_weights.size();
    }
    ss << "]  (" << m_live_weights.size() << " params)";

    g.setColour(UIConstants::Colors::surface_card.withAlpha(0.90f));
    g.fillRect(bounds.getX() + 6.0f, bounds.getY() + 6.0f, bounds.getWidth() - 12.0f, 22.0f);
    g.setColour(UIConstants::Colors::text_white);
    g.setFont(juce::FontOptions(UIConstants::Typography::font_small));
    g.drawText(juce::String(ss.str()), static_cast<int>(bounds.getX() + 12.0f),
               static_cast<int>(bounds.getY() + 6.0f), static_cast<int>(bounds.getWidth() - 24.0f),
               22, juce::Justification::centredLeft, true);

    g.setColour(UIConstants::Canvas::border);
    g.drawRect(bounds.reduced(0.5f), 1.0f);
}

auto SamplerWeightCanvas::draw_at_position(const juce::MouseEvent& e) -> void {
    if (m_params == nullptr || m_active_layer.empty() || m_live_weights.empty()) {
        return;
    }
    const auto plot = getLocalBounds().toFloat().withTrimmedTop(30.0f).reduced(10.0f, 8.0f);
    const float norm_x =
        std::clamp((e.position.x - plot.getX()) / std::max(1.0f, plot.getWidth()), 0.0f, 1.0f);
    const float norm_y = std::clamp(
        (plot.getBottom() - e.position.y) / std::max(1.0f, plot.getHeight()), 0.0f, 1.0f);
    const float val = m_min_val + norm_y * (m_max_val - m_min_val);

    const int n = static_cast<int>(m_live_weights.size());
    const int idx =
        std::clamp(static_cast<int>(std::round(norm_x * static_cast<float>(n - 1))), 0, n - 1);

    if (m_last_drag_idx >= 0 && m_last_drag_idx != idx) {
        const int i0 = std::min(m_last_drag_idx, idx);
        const int i1 = std::max(m_last_drag_idx, idx);
        const float v0 = (m_last_drag_idx < idx) ? m_last_drag_val : val;
        const float v1 = (m_last_drag_idx < idx) ? val : m_last_drag_val;
        const int span = std::max(1, i1 - i0);
        for (int k = i0; k <= i1; ++k) {
            const float t = static_cast<float>(k - i0) / static_cast<float>(span);
            m_live_weights[static_cast<size_t>(k)] = v0 + t * (v1 - v0);
        }
    } else {
        m_live_weights[static_cast<size_t>(idx)] = val;
    }

    m_last_drag_idx = idx;
    m_last_drag_val = val;

    m_bending.set_layer_drawn_weights(m_active_layer, m_live_weights);
    const auto st = m_bending.get_layer_state(m_active_layer);
    m_bending.apply_bending(m_params, m_active_layer, st.scale, st.offset, st.heat, st.memory,
                            false);
    repaint();
}

auto SamplerWeightCanvas::mouseDown(const juce::MouseEvent& e) -> void {
    m_is_dragging = true;
    m_last_drag_idx = -1;
    draw_at_position(e);
}

auto SamplerWeightCanvas::mouseDrag(const juce::MouseEvent& e) -> void {
    if (m_is_dragging) {
        draw_at_position(e);
    }
}

auto SamplerWeightCanvas::mouseUp(const juce::MouseEvent&) -> void {
    if (!m_is_dragging) {
        return;
    }
    m_is_dragging = false;
    m_last_drag_idx = -1;
    if (on_weights_edited && !m_active_layer.empty()) {
        on_weights_edited(m_active_layer);
    }
}
