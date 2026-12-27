import SwiftUI

enum ObsidianTheme {
    static let background = Color(red: 0.035, green: 0.051, blue: 0.086) // #090D16
    static let slate = Color(red: 0.067, green: 0.094, blue: 0.153)      // #111827
    static let textPrimary = Color(red: 0.973, green: 0.980, blue: 0.988)
    static let textMuted = Color(red: 0.580, green: 0.639, blue: 0.722)
}

struct GlassCardModifier: ViewModifier {
    var cornerRadius: CGFloat = 18

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(ObsidianTheme.slate.opacity(0.68))
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .stroke(Color.white.opacity(0.11), lineWidth: 1)
            )
    }
}

struct GlassPillModifier: ViewModifier {
    var strokeColor: Color = Color.white.opacity(0.12)

    func body(content: Content) -> some View {
        content
            .background(
                Capsule(style: .continuous)
                    .fill(ObsidianTheme.background.opacity(0.72))
                    .background(.ultraThinMaterial, in: Capsule(style: .continuous))
            )
            .overlay(
                Capsule(style: .continuous)
                    .stroke(strokeColor, lineWidth: 1)
            )
    }
}

struct GlassSoftModifier: ViewModifier {
    var cornerRadius: CGFloat = 14

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color.white.opacity(0.05))
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .stroke(Color.white.opacity(0.09), lineWidth: 1)
            )
    }
}

extension View {
    func glassCard(cornerRadius: CGFloat = 18) -> some View {
        modifier(GlassCardModifier(cornerRadius: cornerRadius))
    }

    func glassPill(stroke: Color = Color.white.opacity(0.12)) -> some View {
        modifier(GlassPillModifier(strokeColor: stroke))
    }

    func glassSoft(cornerRadius: CGFloat = 14) -> some View {
        modifier(GlassSoftModifier(cornerRadius: cornerRadius))
    }
}

struct FloatingTabBar: View {
    @Binding var activeTab: AppTab

    var body: some View {
        HStack(spacing: 4) {
            ForEach(AppTab.allCases, id: \.self) { tab in
                let isSelected = activeTab == tab
                Button {
                    withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
                        activeTab = tab
                    }
                } label: {
                    VStack(spacing: 3) {
                        Image(systemName: tab.systemImage)
                            .font(.system(size: 16, weight: .semibold))
                        Text(tab.title)
                            .font(.system(size: 10, weight: .semibold))
                    }
                    .foregroundStyle(isSelected ? ObsidianTheme.textPrimary : ObsidianTheme.textMuted)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
                    .background(
                        RoundedRectangle(cornerRadius: 20, style: .continuous)
                            .fill(isSelected ? Color.white.opacity(0.15) : Color.clear)
                    )
                }
                .buttonStyle(.plain)
            }
        }
        .padding(6)
        .background(
            RoundedRectangle(cornerRadius: 26, style: .continuous)
                .fill(ObsidianTheme.background.opacity(0.78))
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 26, style: .continuous))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 26, style: .continuous)
                .stroke(Color.white.opacity(0.13), lineWidth: 1)
        )
        .shadow(color: .black.opacity(0.45), radius: 18, y: 8)
        .padding(.horizontal, 14)
    }
}
