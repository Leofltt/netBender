#include "SamplerWeightBendPanel.h"
#include "../ui/UIConstants.h"

#include <algorithm>
#include <random>

SamplerWeightBendPanel::SamplerWeightBendPanel(IBendableParameters* params,
                                               BendingManager& bending_manager)
    : m_params(params), m_bending(bending_manager) {
    m_toggle_canvas_btn.setClickingTogglesState(true);
    m_toggle_canvas_btn.setColour(juce::TextButton::buttonOnColourId, UIConstants::Colors::violet);
    m_toggle_canvas_btn.setColour(juce::TextButton::buttonColourId,
                                  UIConstants::Colors::surface_card);
    m_toggle_canvas_btn.onClick = [this]() {
        m_canvas_shown = m_toggle_canvas_btn.getToggleState();
        m_toggle_canvas_btn.setButtonText(m_canvas_shown ? "SHOW GRID" : "SHOW WEIGHTS");
        if (on_toggle_canvas) {
            on_toggle_canvas(m_canvas_shown);
        }
    };
    addAndMakeVisible(m_toggle_canvas_btn);

    auto setup_scope = [this](juce::TextButton& btn, ScopeFilter scope) {
        btn.setRadioGroupId(103);
        btn.setClickingTogglesState(true);
        btn.setColour(juce::TextButton::buttonOnColourId, UIConstants::Colors::violet);
        btn.setColour(juce::TextButton::buttonColourId, UIConstants::Colors::surface_card);
        btn.onClick = [this, scope]() {
            m_scope = scope;
            rebuild_layer_combo();
        };
        addAndMakeVisible(btn);
    };
    setup_scope(m_scope_dit_btn, ScopeFilter::DiT);
    setup_scope(m_scope_prompt_btn, ScopeFilter::Prompt);
    setup_scope(m_scope_ae_btn, ScopeFilter::AE);
    setup_scope(m_scope_all_btn, ScopeFilter::All);
    m_scope_dit_btn.setToggleState(true, juce::dontSendNotification);

    m_cat_label.setColour(juce::Label::textColourId, UIConstants::Colors::text_muted);
    m_cat_label.setFont(juce::FontOptions(UIConstants::Typography::font_small));
    addAndMakeVisible(m_cat_label);

    m_cat_combo.addItem("All Types", 1);
    m_cat_combo.addItem("Norm / DyT", 2);
    m_cat_combo.addItem("Attention", 3);
    m_cat_combo.addItem("Linear / Proj", 4);
    m_cat_combo.addItem("Bias", 5);
    m_cat_combo.addItem("Other", 6);
    m_cat_combo.setSelectedId(1, juce::dontSendNotification);
    m_cat_combo.onChange = [this]() { rebuild_layer_combo(); };
    addAndMakeVisible(m_cat_combo);

    m_layer_label.setColour(juce::Label::textColourId, UIConstants::Colors::text_muted);
    m_layer_label.setFont(juce::FontOptions(UIConstants::Typography::font_small));
    addAndMakeVisible(m_layer_label);

    m_layer_combo.onChange = [this]() {
        sync_sliders_from_layer();
        if (on_layer_selected) {
            on_layer_selected(get_selected_layer());
        }
    };
    addAndMakeVisible(m_layer_combo);

    auto setup_slider = [this](juce::Label& lbl, juce::Slider& sl, double min_v, double max_v,
                               double step, double init_v) {
        lbl.setColour(juce::Label::textColourId, UIConstants::Colors::text_muted);
        lbl.setFont(juce::FontOptions(UIConstants::Typography::font_small));
        addAndMakeVisible(lbl);
        sl.setSliderStyle(juce::Slider::LinearHorizontal);
        sl.setTextBoxStyle(juce::Slider::TextBoxRight, false, 46, 18);
        sl.setRange(min_v, max_v, step);
        sl.setValue(init_v, juce::dontSendNotification);
        sl.onDragStart = [this]() {
            if (on_drag_peek_start) {
                on_drag_peek_start();
            }
        };
        sl.onValueChange = [this]() { push_sliders_to_backend(false); };
        sl.onDragEnd = [this]() {
            push_sliders_to_backend(true);
            if (on_drag_peek_end) {
                on_drag_peek_end();
            }
        };
        addAndMakeVisible(sl);
    };

    setup_slider(m_scale_label, m_scale_slider, -3.0, 3.0, 0.02, 1.0);
    setup_slider(m_offset_label, m_offset_slider, -2.0, 2.0, 0.01, 0.0);
    setup_slider(m_heat_label, m_heat_slider, 0.0, 1.0, 0.01, 0.0);
    setup_slider(m_bridge_depth_label, m_bridge_depth_slider, 0.0, 1.0, 0.01, 0.0);

    m_bridge_src_label.setColour(juce::Label::textColourId, UIConstants::Colors::text_muted);
    m_bridge_src_label.setFont(juce::FontOptions(UIConstants::Typography::font_small));
    addAndMakeVisible(m_bridge_src_label);

    m_bridge_src_combo.onChange = [this]() {
        const auto layer = get_selected_layer();
        if (layer.empty()) {
            return;
        }
        const int idx = m_bridge_src_combo.getSelectedItemIndex();
        const std::string src = (idx > 0 && idx - 1 < static_cast<int>(m_all_layers.size()))
                                    ? m_all_layers[static_cast<size_t>(idx - 1)]
                                    : "";
        m_bending.set_layer_bridge_source(layer, src);
        push_sliders_to_backend(m_bridge_depth_slider.getValue() > 1e-4);
    };
    addAndMakeVisible(m_bridge_src_combo);

    m_invert_btn.onClick = [this]() {
        const auto layer = get_selected_layer();
        if (m_params == nullptr || layer.empty()) {
            return;
        }
        auto weights = m_params->get_layer_weights(layer);
        for (float& w : weights) {
            w = -w;
        }
        m_bending.set_layer_drawn_weights(layer, weights);
        push_sliders_to_backend(true);
    };
    addAndMakeVisible(m_invert_btn);

    m_scramble_btn.onClick = [this]() {
        const auto layer = get_selected_layer();
        if (m_params == nullptr || layer.empty()) {
            return;
        }
        auto weights = m_params->get_layer_weights(layer);
        static thread_local std::mt19937 rng{std::random_device{}()};
        std::shuffle(weights.begin(), weights.end(), rng);
        m_bending.set_layer_drawn_weights(layer, weights);
        push_sliders_to_backend(true);
    };
    addAndMakeVisible(m_scramble_btn);

    m_reset_layer_btn.onClick = [this]() {
        const auto layer = get_selected_layer();
        if (layer.empty()) {
            return;
        }
        m_bending.clear_layer_bending(layer);
        if (m_params != nullptr) {
            m_params->reset_layer_weights(layer);
        }
        sync_sliders_from_layer();
        if (on_canvas_repaint) {
            on_canvas_repaint();
        }
        if (on_weight_changed) {
            on_weight_changed(layer);
        }
    };
    addAndMakeVisible(m_reset_layer_btn);

    m_reset_all_btn.onClick = [this]() {
        m_bending.clear_all_layer_bending();
        if (m_params != nullptr) {
            m_params->reset_all_layer_weights();
        }
        sync_sliders_from_layer();
        if (on_canvas_repaint) {
            on_canvas_repaint();
        }
        if (on_weight_changed) {
            on_weight_changed("");
        }
    };
    addAndMakeVisible(m_reset_all_btn);
}

auto SamplerWeightBendPanel::set_canvas_shown(bool shown) -> void {
    m_canvas_shown = shown;
    m_toggle_canvas_btn.setToggleState(shown, juce::dontSendNotification);
    m_toggle_canvas_btn.setButtonText(shown ? "SHOW GRID" : "SHOW WEIGHTS");
}

auto SamplerWeightBendPanel::refresh_layers() -> void {
    m_all_layers.clear();
    if (m_params != nullptr) {
        m_all_layers = m_params->get_available_layers();
    }

    m_bridge_src_combo.clear(juce::dontSendNotification);
    m_bridge_src_combo.addItem("(None)", 1);
    int item_id = 2;
    for (const auto& name : m_all_layers) {
        m_bridge_src_combo.addItem(name, item_id++);
    }
    m_bridge_src_combo.setSelectedId(1, juce::dontSendNotification);

    rebuild_layer_combo();
}

auto SamplerWeightBendPanel::rebuild_layer_combo() -> void {
    const std::string prev = get_selected_layer();
    m_filtered_layers.clear();
    m_layer_combo.clear(juce::dontSendNotification);

    const int cat_id = m_cat_combo.getSelectedId();
    for (const auto& name : m_all_layers) {
        const auto sub = BendingManager::classify_subsystem(name);
        if (m_scope == ScopeFilter::DiT && sub != LayerSubsystem::DiT) {
            continue;
        }
        if (m_scope == ScopeFilter::Prompt && sub != LayerSubsystem::PromptHead) {
            continue;
        }
        if (m_scope == ScopeFilter::AE && sub != LayerSubsystem::Autoencoder) {
            continue;
        }
        const auto cat = BendingManager::classify_layer(name);
        if (cat_id == 2 && cat != LayerCategory::Norm) {
            continue;
        }
        if (cat_id == 3 && cat != LayerCategory::Attention) {
            continue;
        }
        if (cat_id == 4 && cat != LayerCategory::Linear) {
            continue;
        }
        if (cat_id == 5 && cat != LayerCategory::Bias) {
            continue;
        }
        if (cat_id == 6 && cat != LayerCategory::Other) {
            continue;
        }
        m_filtered_layers.push_back(name);
    }

    if (m_filtered_layers.empty()) {
        m_layer_combo.addItem(
            m_all_layers.empty() ? "No promoted weights (--bend-mode delegate)" : "(No match)", 1);
        m_layer_combo.setSelectedId(1, juce::dontSendNotification);
        if (on_layer_selected) {
            on_layer_selected("");
        }
        return;
    }

    int restore_id = 1;
    for (size_t i = 0; i < m_filtered_layers.size(); ++i) {
        m_layer_combo.addItem(m_filtered_layers[i], static_cast<int>(i) + 1);
        if (m_filtered_layers[i] == prev) {
            restore_id = static_cast<int>(i) + 1;
        }
    }
    m_layer_combo.setSelectedId(restore_id, juce::dontSendNotification);
    sync_sliders_from_layer();
    if (on_layer_selected) {
        on_layer_selected(get_selected_layer());
    }
}

auto SamplerWeightBendPanel::get_selected_layer() const -> std::string {
    const int idx = m_layer_combo.getSelectedItemIndex();
    if (idx < 0 || idx >= static_cast<int>(m_filtered_layers.size())) {
        return "";
    }
    return m_filtered_layers[static_cast<size_t>(idx)];
}

auto SamplerWeightBendPanel::sync_sliders_from_layer() -> void {
    const auto layer = get_selected_layer();
    if (layer.empty()) {
        m_scale_slider.setValue(1.0, juce::dontSendNotification);
        m_offset_slider.setValue(0.0, juce::dontSendNotification);
        m_heat_slider.setValue(0.0, juce::dontSendNotification);
        m_bridge_depth_slider.setValue(0.0, juce::dontSendNotification);
        m_bridge_src_combo.setSelectedId(1, juce::dontSendNotification);
        return;
    }
    const auto st = m_bending.get_layer_state(layer);
    m_scale_slider.setValue(st.scale, juce::dontSendNotification);
    m_offset_slider.setValue(st.offset, juce::dontSendNotification);
    m_heat_slider.setValue(st.heat, juce::dontSendNotification);
    m_bridge_depth_slider.setValue(st.bridgeDepth, juce::dontSendNotification);

    int bridge_id = 1;
    if (!st.bridgeSourceLayer.empty()) {
        for (size_t i = 0; i < m_all_layers.size(); ++i) {
            if (m_all_layers[i] == st.bridgeSourceLayer) {
                bridge_id = static_cast<int>(i) + 2;
                break;
            }
        }
    }
    m_bridge_src_combo.setSelectedId(bridge_id, juce::dontSendNotification);
}

auto SamplerWeightBendPanel::push_sliders_to_backend(bool notify_regen) -> void {
    const auto layer = get_selected_layer();
    if (m_params == nullptr || layer.empty()) {
        return;
    }
    const float sc = static_cast<float>(m_scale_slider.getValue());
    const float off = static_cast<float>(m_offset_slider.getValue());
    const float ht = static_cast<float>(m_heat_slider.getValue());
    const float br_d = static_cast<float>(m_bridge_depth_slider.getValue());

    m_bending.set_layer_bridge_depth(layer, br_d);
    m_bending.apply_bending(m_params, layer, sc, off, ht, -1.0f, false);

    if (on_canvas_repaint) {
        on_canvas_repaint();
    }
    if (notify_regen && on_weight_changed) {
        on_weight_changed(layer);
    }
}

auto SamplerWeightBendPanel::paint(juce::Graphics& g) -> void {
    const auto bounds = getLocalBounds().toFloat();
    g.setColour(UIConstants::Colors::surface_panel);
    g.fillRect(bounds);
    g.setColour(UIConstants::Colors::border_subtle);
    g.drawRect(bounds, 1.0f);
}

auto SamplerWeightBendPanel::resized() -> void {
    auto area = getLocalBounds().reduced(8);

    m_toggle_canvas_btn.setBounds(area.removeFromTop(24));
    area.removeFromTop(6);

    auto scope_row = area.removeFromTop(22);
    const int sw = std::max(36, (scope_row.getWidth() - 12) / 4);
    m_scope_dit_btn.setBounds(scope_row.removeFromLeft(sw));
    scope_row.removeFromLeft(4);
    m_scope_prompt_btn.setBounds(scope_row.removeFromLeft(sw));
    scope_row.removeFromLeft(4);
    m_scope_ae_btn.setBounds(scope_row.removeFromLeft(sw));
    scope_row.removeFromLeft(4);
    m_scope_all_btn.setBounds(scope_row);

    area.removeFromTop(6);
    auto cat_row = area.removeFromTop(22);
    m_cat_label.setBounds(cat_row.removeFromLeft(50));
    m_cat_combo.setBounds(cat_row);

    area.removeFromTop(4);
    auto layer_row = area.removeFromTop(22);
    m_layer_label.setBounds(layer_row.removeFromLeft(50));
    m_layer_combo.setBounds(layer_row);

    auto place_slider = [&](juce::Label& lbl, juce::Slider& sl) {
        area.removeFromTop(6);
        auto r = area.removeFromTop(20);
        lbl.setBounds(r.removeFromLeft(54));
        sl.setBounds(r);
    };
    place_slider(m_scale_label, m_scale_slider);
    place_slider(m_offset_label, m_offset_slider);
    place_slider(m_heat_label, m_heat_slider);

    area.removeFromTop(6);
    auto bridge_row = area.removeFromTop(22);
    m_bridge_src_label.setBounds(bridge_row.removeFromLeft(54));
    m_bridge_src_combo.setBounds(bridge_row);

    place_slider(m_bridge_depth_label, m_bridge_depth_slider);

    area.removeFromTop(10);
    auto act_row1 = area.removeFromTop(24);
    const int hw = std::max(40, (act_row1.getWidth() - 4) / 2);
    m_invert_btn.setBounds(act_row1.removeFromLeft(hw));
    act_row1.removeFromLeft(4);
    m_scramble_btn.setBounds(act_row1);

    area.removeFromTop(4);
    auto act_row2 = area.removeFromTop(24);
    m_reset_layer_btn.setBounds(act_row2.removeFromLeft(hw));
    act_row2.removeFromLeft(4);
    m_reset_all_btn.setBounds(act_row2);
}
