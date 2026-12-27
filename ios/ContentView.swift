import SwiftUI

@main
struct GolfShotTracerApp: App {
    @StateObject private var modelManager = ModelManager()
    @StateObject private var store = AppStore()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(modelManager)
                .environmentObject(store)
                .preferredColorScheme(.dark)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject private var store: AppStore

    var body: some View {
        ZStack {
            ObsidianTheme.background.ignoresSafeArea()

            Group {
                switch store.activeTab {
                case .tracer:
                    TracerTabView()
                case .sessions:
                    SessionsTabView()
                case .share:
                    ShareTabView()
                case .pipeline:
                    PipelineTabView()
                }
            }

            // Floating Toast Notification
            VStack {
                if let toast = store.toastMessage {
                    HStack(spacing: 8) {
                        Circle()
                            .fill(store.accent.color)
                            .frame(width: 8, height: 8)
                        Text(toast)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.white)
                        Spacer()
                        Button {
                            store.toastMessage = nil
                        } label: {
                            Image(systemName: "xmark")
                                .font(.caption2.bold())
                                .foregroundStyle(ObsidianTheme.textMuted)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .glassPill()
                    .padding(.horizontal, 16)
                    .padding(.top, 8)
                    .transition(.move(edge: .top).combined(with: .opacity))
                }
                Spacer()
            }
            .animation(.easeInOut(duration: 0.2), value: store.toastMessage)

            // Floating 4-Tab Glass Navigation Bar
            VStack {
                Spacer()
                FloatingTabBar(activeTab: $store.activeTab)
                    .padding(.bottom, 8)
            }
        }
    }
}
