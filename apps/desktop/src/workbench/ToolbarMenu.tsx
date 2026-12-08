import type { ReactNode } from 'react';

interface ToolbarMenuProps {
  className?: string;
  label?: string;
  summary: ReactNode;
  children: ReactNode;
}

function closeMenu(menu: HTMLDetailsElement) {
  menu.querySelector('summary')?.focus();
  menu.open = false;
}

export function ToolbarMenu({ className, label, summary, children }: ToolbarMenuProps) {
  return (
    <details
      className={className ? `toolbar-menu ${className}` : 'toolbar-menu'}
      onBlur={event => {
        if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false;
      }}
      onKeyDown={event => {
        if (event.key === 'Escape' && event.currentTarget.open) {
          event.preventDefault();
          closeMenu(event.currentTarget);
        }
      }}
    >
      <summary aria-label={label} title={label}>{summary}</summary>
      <div className="toolbar-menu-options" onClick={event => {
        if (!(event.target instanceof Element) || !event.target.closest('button:enabled')) return;
        const menu = event.currentTarget.parentElement;
        if (menu instanceof HTMLDetailsElement) closeMenu(menu);
      }}>
        {children}
      </div>
    </details>
  );
}
