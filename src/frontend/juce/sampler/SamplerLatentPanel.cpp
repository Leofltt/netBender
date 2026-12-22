#include "SamplerLatentPanel.h"
#include "../ui/UIConstants.h"

#include <algorithm>

// =============================================================================
// XYPad
// =============================================================================

auto SamplerLatentPanel::XYPad::set_xy(float x, float y) -> void {
    m_x = std::clamp(x, -1.0f, 1.0f);
    m_y = std::clamp(y, -1.0f, 1.0f);
    repaint();
}

auto SamplerLatentPanel::XYPad::update_from_event(const juce::MouseEvent& e) -> void {
    const float w = std::max(1.0f, static_cast<float>(getWidth()));
    const float h = std::max(1.0f, static_cast<float>(getHeight()));
    m_x = std::clamp((static_cast<float>(e.x) / w) * 2.0f - 1.0f, -1.0f, 1.0f);
    m_y = std::clamp((1.0f - static_cast<float>(e.y) / h) * 2.0f - 1.0f, -1.0f, 1.0f);
    if (on_changed) {
        on_changed(m_x, m_y);
    }
    repaint();
}

auto SamplerLatentPanel::XYPad::mouseDown(const juce::MouseEvent& e) -> void {
    update_from_event(e);
}

auto SamplerLatentPanel::XYPad::mouseDrag(const juce::MouseEvent& e) -> void {
    update_from_event(e);
}

auto SamplerLatentPanel::XYPad::mouseUp(const juce::MouseEvent&) -> void {
    if (on_drag_end) {
        on_drag_end();
    }
}

auto SamplerLatentPanel::XYPad::paint(juce::Graphics& g) -> void {
    const auto bounds = getLocalBounds().toFloat();
    g.setColour(UIConstants::Canvas::inner_canvas);
    g.fillRect(bounds);

    // Subtle 4x4 grid + center cross
    g.setColour(UIConstants::Canvas::grid_minor);
    for (int i = 1; i < 4; ++i) {
        const float f = static_cast<float>(i) / 4.0f;
        g.drawHorizontalLine(static_cast<int>(bounds.getY() + f * bounds.getHeight()),
                             bounds.getX() + 2.0f, bounds.getRight() - 2.0f);
        g.drawVerticalLine(static_cast<int>(bounds.getX() + f * bounds.getWidth()),
                           bounds.getY() + 2.0f, bounds.getBottom() - 2.0f);
    }

    const float px = bounds.getX() + (m_x * 0.5f + 0.5f) * bounds.getWidth();
    const float py = bounds.getY() + (0.5f - m_y * 0.5f) * bounds.getHeight();
    g.setColour(UIConstants::Colors::violet.withAlpha(0.35f));
    g.drawHorizontalLine(static_cast<int>(py), bounds.getX() + 1.0f, bounds.getRight() - 1.0f);
    g.drawVerticalLine(static_cast<int>(px), bounds.getY() + 1.0f, bounds.getBottom() - 1.0f);

    g.setColour(UIConstants::Colors::lilac);
    g.fillEllipse(px - 5.0f, py - 5.0f, 10.0f, 10.0f);
    g.setColour(UIConstants::Colors::text_white);
    g.drawEllipse(px - 5.0f, py - 5.0f, 10.0f, 10.0f, 1.2f);

    g.setColour(UIConstants::Colors::border_medium);
    g.drawRect(bounds, 1.0f);
}

// =============================================================================
// SamplerLatentPanel
// =============================================================================

SamplerLatentPanel::SamplerLatentPanel(LatentTerrainEngine& latent_terrain)
    : m_terrain(latent_terrain) {
    m_enable_toggle.setToggleState(m_terrain.is_enabled(), juce::dontSendNotification);
    m_enable_toggle.onClick = [this]() { push_to_engine(true); };
    addAndMakeVisible(m_enable_toggle);

    m_reset_button.onClick = [this]() {
        reset_all();
        push_to_engine(true);
    };
    addAndMakeVisible(m_reset_button);

    m_xy_pad.on_changed = [this](float x, float y) { m_terrain.set_coords(x, y); };
    m_xy_pad.on_drag_end = [this]() { push_to_engine(true); };
    addAndMakeVisible(m_xy_pad);

    m_mode_label.setColour(juce::Label::textColourId, UIConstants::Colors::text_muted);
    m_mode_label.setFont(juce::FontOptions(UIConstants::Typography::font_small));
    addAndMakeVisible(m_mode_label);

    m_mode_combo.addItem("FourierOrbit", 1);
    m_mode_combo.addItem("LatentSlew", 2);
    m_mode_combo.addItem("Quantize", 3);
    m_mode_combo.setSelectedId(static_cast<int>(m_terrain.get_mode()) + 1,
                               juce::dontSendNotification);
    m_mode_combo.onChange = [this]() { push_to_engine(true); };
    addAndMakeVisible(m_mode_combo);

    auto setup_slider = [this](juce::Label& lbl, juce::Slider& sl, double min_v, double max_v,
                               double step, double init_v) {
        lbl.setColour(juce::Label::textColourId, UIConstants::Colors::text_muted);
        lbl.setFont(juce::FontOptions(UIConstants::Typography::font_small));
        addAndMakeVisible(lbl);
        sl.setSliderStyle(juce::Slider::LinearHorizontal);
        sl.setTextBoxStyle(juce::Slider::TextBoxRight, false, 46, 18);
        sl.setRange(min_v, max_v, step);
        sl.setValue(init_v, juce::dontSendNotification);
        sl.onValueChange = [this]() { push_to_engine(false); };
        sl.onDragEnd = [this]() { push_to_engine(true); };
        addAndMakeVisible(sl);
    };

    setup_slider(m_depth_label, m_depth_slider, 0.0, 2.0, 0.02, m_terrain.get_depth());
    setup_slider(m_slew_label, m_slew_slider, 0.0, 0.98, 0.01, m_terrain.get_slew());
}

auto SamplerLatentPanel::reset_all() -> void {
    m_xy_pad.set_xy(0.0f, 0.0f);
    m_terrain.set_coords(0.0f, 0.0f);
    m_depth_slider.setValue(0.5, juce::dontSendNotification);
    m_slew_slider.setValue(0.0, juce::dontSendNotification);
    m_terrain.reset();
}

auto SamplerLatentPanel::push_to_engine(bool trigger_redecode) -> void {
    m_terrain.set_enabled(m_enable_toggle.getToggleState());
    const int mode_id = m_mode_combo.getSelectedId();
    if (mode_id == 2) {
        m_terrain.set_mode(LatentMode::LatentSlew);
    } else if (mode_id == 3) {
        m_terrain.set_mode(LatentMode::Quantize);
    } else {
        m_terrain.set_mode(LatentMode::FourierOrbit);
    }
    m_terrain.set_depth(static_cast<float>(m_depth_slider.getValue()));
    m_terrain.set_slew(static_cast<float>(m_slew_slider.getValue()));

    if (trigger_redecode && on_latent_changed) {
        on_latent_changed();
    }
}

auto SamplerLatentPanel::paint(juce::Graphics& g) -> void {
    const auto bounds = getLocalBounds().toFloat();
    g.setColour(UIConstants::Colors::surface_panel);
    g.fillRect(bounds);
    g.setColour(UIConstants::Colors::border_subtle);
    g.drawRect(bounds, 1.0f);
}

auto SamplerLatentPanel::resized() -> void {
    auto area = getLocalBounds().reduced(8);

    auto top = area.removeFromTop(24);
    m_enable_toggle.setBounds(top.removeFromLeft(110));
    m_reset_button.setBounds(top.removeFromRight(64));

    area.removeFromTop(8);
    const int pad_h = std::clamp(area.getHeight() / 2, 120, 220);
    m_xy_pad.setBounds(area.removeFromTop(pad_h));

    area.removeFromTop(10);
    auto mode_row = area.removeFromTop(22);
    m_mode_label.setBounds(mode_row.removeFromLeft(54));
    m_mode_combo.setBounds(mode_row);

    auto place_slider = [&](juce::Label& lbl, juce::Slider& sl) {
        area.removeFromTop(6);
        auto r = area.removeFromTop(20);
        lbl.setBounds(r.removeFromLeft(54));
        sl.setBounds(r);
    };
    place_slider(m_depth_label, m_depth_slider);
    place_slider(m_slew_label, m_slew_slider);
}
